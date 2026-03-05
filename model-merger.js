/**
 * Æther Model Merger Utility
 * Purpose: Merges multiple checkpoints to retain semantic history and stabilize weights.
 * Handles vocabulary re-mapping to prevent ID collisions from restarted vocabularies.
 * 
 * SEQUENTIAL OOM-SAFE VERSION with CONFIG PROTECTION
 */

import fs from 'fs/promises';

/**
 * Robustly extracts Word -> ID mapping regardless of vocab orientation.
 * Some files use {ID: Word}, others use {Word: ID}.
 */
function getNormalizedVocab(ownVocab) {
    if (!ownVocab) return new Map();
    const entries = Object.entries(ownVocab);
    if (entries.length === 0) return new Map();

    const [firstKey, firstVal] = entries[0];
    const wordToId = new Map();

    if (typeof firstVal === 'string') {
        // Format is { ID: Word }
        entries.forEach(([id, word]) => wordToId.set(word, parseInt(id)));
    } else {
        // Format is { Word: ID }
        entries.forEach(([word, id]) => wordToId.set(word, parseInt(id)));
    }
    return wordToId;
}

/**
 * Merges prior versions by averaging weights and semantic embeddings.
 * Supports Global Vocab Remapping to handle restarted vocabularies.
 * SEQUENTIAL VERSION (Modified from Original)
 */
export async function mergePriorVersions(checkpoints, options = { allowVocabExpansion: true }) {
    if (checkpoints.length === 0) throw new Error("No checkpoints to merge");

    console.log(`\n🔄 Starting Sequential Logic Merge of ${checkpoints.length} checkpoints...`);

    // --- 1. Global Vocab Reconstruction (First Scan) ---
    console.log("   Phase 1: Scanning Vocabularies...");
    const allWords = new Set();
    const checkpointVocabs = [];
    let lastArchitecture = null;
    let lastMetadata = null;
    let lastCp = null;

    // Scanning Pass
    for (const cpPath of checkpoints) {
        let cp;
        if (typeof cpPath === 'string') {
            try {
                const data = await fs.readFile(cpPath, 'utf8');
                cp = JSON.parse(data);
            } catch (e) { console.warn("Failed to load", cpPath); continue; }
        } else {
            cp = cpPath;
        }

        const vocabMap = getNormalizedVocab(cp.ownVocab);
        checkpointVocabs.push(vocabMap);

        for (const word of vocabMap.keys()) allWords.add(word);

        lastArchitecture = cp.architecture;
        lastMetadata = cp.metadata;
        lastCp = cp; // Keep one for initialization

        // Free memory unless it's the last one
        if (cpPath !== checkpoints[checkpoints.length - 1]) {
            cp = null;
        }
        if (global.gc) global.gc();
    }

    const sortedWords = Array.from(allWords).sort();
    const globalVocabSize = sortedWords.length;

    const globalOwnVocab = {};
    const wordToGlobalId = new Map();
    sortedWords.forEach((word, idx) => {
        globalOwnVocab[idx] = word;
        wordToGlobalId.set(word, idx);
    });

    console.log(`   Unified vocabulary: ${globalVocabSize} words.`);

    // Extract keys from lastCp before we clear its weights in the merged object
    const weightKeys = Object.keys(lastCp.weights || {});

    // --- 2. Initialize Merged Structure ---
    const merged = {
        ...JSON.parse(JSON.stringify(lastCp)),
        ownVocab: globalOwnVocab,
        architecture: {
            ...lastArchitecture,
            vocabSize: globalVocabSize
        },
        metadata: {
            ...lastMetadata,
            mergeDate: new Date().toISOString(),
            versionsMerged: checkpoints.length,
            method: "Sequential Global Vocab Remapping"
        },
        vocab: {},
        weights: {},
        semanticEmbeddings: {}
    };

    // Free lastCp references we don't need anymore, but keep architecture info
    const lastWeights = lastCp.weights;
    lastCp = null;
    if (global.gc) global.gc();

    // --- 3. Sequential Accumulation & Averaging ---
    console.log("   Phase 2: Sequential Weighted Accumulation...");

    // Total weight for normalization
    let totalWeight = 0;
    const checkpointWeights = [];

    for (let i = 0; i < checkpoints.length; i++) {
        // LINEAR WEIGHT: Newer versions get more weight
        // i=0 (oldest) -> weight 1, i=count-1 (newest) -> weight count
        const w = i + 1;
        checkpointWeights.push(w);
        totalWeight += w;
    }

    const hiddenSize = merged.architecture.tokenHiddenSize || 512;

    // Initialize Accumulators
    // { Key: { data: Float32Array, counts: Float32Array } }
    const accumulators = {};
    const embeddingDim = 960; // SmolLM2-360M dimensions

    for (const key of weightKeys) {
        if (key.includes('grammar') || key.includes('map') || key === 'structure_data') continue;

        const isOutputLayer = key.includes('_2') || key.endsWith('W2') || key.endsWith('b2');
        const isBias = key.startsWith('b_') || key.startsWith('b');
        let size = 0;

        // Try to get size from lastWeights if available
        if (lastWeights && lastWeights[key]) {
            const w = lastWeights[key];
            if (isOutputLayer) {
                if (isBias) size = globalVocabSize;
                else size = hiddenSize * globalVocabSize;
            } else {
                size = w.length;
            }
        }

        if (size === 0) continue;

        accumulators[key] = {
            data: new Float32Array(size).fill(0),
            counts: new Float32Array(isOutputLayer ? (isBias ? size : size / hiddenSize) : 1).fill(0),
            checkpointsIncluded: 0
        };

        if (!isOutputLayer) accumulators[key].counts[0] = 0;
    }

    // Accumulate Loop
    for (let i = 0; i < checkpoints.length; i++) {
        const cpPath = checkpoints[i];
        const cpWeight = checkpointWeights[i]; // <--- Fixed definition
        console.log(`      Merging ${i + 1}/${checkpoints.length} (${cpWeight}x weight)...`);

        let cp;
        try {
            cp = JSON.parse(await fs.readFile(cpPath, 'utf8'));
        } catch (e) { continue; }

        const localVocabMap = checkpointVocabs[i];

        for (const key of weightKeys) {
            // Clean Architecture: Explicitly skip legacy NTP weights
            if (key.includes('_token_')) continue;

            if (!accumulators[key] || !cp.weights[key]) continue;

            const acc = accumulators[key];
            const w = cp.weights[key];
            const isOutputLayer = key.includes('_2') || key.endsWith('W2') || key.endsWith('b2');
            const isBias = key.startsWith('b_') || key.startsWith('b');

            if (isOutputLayer) {
                if (isBias) {
                    const sourceVocabSize = w.length;
                    localVocabMap.forEach((id, word) => {
                        const gId = wordToGlobalId.get(word);
                        if (gId !== undefined && id < sourceVocabSize) {
                            const val = w[id];
                            if (val !== undefined && !isNaN(val)) {
                                acc.data[gId] += val * cpWeight;
                                acc.counts[gId] += cpWeight;
                            }
                        }
                    });
                } else {
                    // Robust vocabulary remapping: Infer source capacity from weight array
                    const sourceVocabSize = (w.length / hiddenSize);
                    localVocabMap.forEach((id, word) => {
                        const gId = wordToGlobalId.get(word);
                        // Ensure id is within bounds of the source weights
                        if (gId !== undefined && id < sourceVocabSize) {
                            for (let h = 0; h < hiddenSize; h++) {
                                const val = w[h * sourceVocabSize + id];
                                if (val !== undefined && !isNaN(val)) {
                                    acc.data[h * globalVocabSize + gId] += val * cpWeight;
                                }
                            }
                            acc.counts[gId] += cpWeight;
                        }
                    });
                }
            } else {
                if (w.length === acc.data.length) {
                    for (let k = 0; k < w.length; k++) acc.data[k] += w[k] * cpWeight;
                    acc.counts[0] += cpWeight;
                    acc.checkpointsIncluded++;
                } else {
                    console.warn(`      ⚠️  ${key} skipped in ${cpPath} due to size mismatch: ${w.length} vs ${acc.data.length}`);
                }
            }
        }

        // Semantic Embeddings
        if (!accumulators['semantic']) {
            accumulators['semantic'] = {
                data: new Float32Array(globalVocabSize * embeddingDim).fill(0),
                counts: new Float32Array(globalVocabSize).fill(0)
            };
        }

        if (cp.semanticEmbeddings) {
            localVocabMap.forEach((id, word) => {
                const gId = wordToGlobalId.get(word);
                const vec = cp.semanticEmbeddings[id];
                if (gId !== undefined && vec) {
                    const offset = gId * embeddingDim;
                    for (let d = 0; d < embeddingDim; d++) {
                        accumulators['semantic'].data[offset + d] += vec[d] * cpWeight;
                    }
                    accumulators['semantic'].counts[gId] += cpWeight;
                }
            });
        }

        // Vocab/GPT
        const localRevMap = new Map();
        localVocabMap.forEach((id, w) => localRevMap.set(id, w));

        if (cp.vocab) {
            Object.entries(cp.vocab).forEach(([gptId, localId]) => {
                const w = localRevMap.get(localId);
                if (w) {
                    const gId = wordToGlobalId.get(w);
                    if (gId !== undefined) merged.vocab[gptId] = gId;
                }
            });
        }

        cp = null;
        if (global.gc) global.gc();
    }

    // --- 4. Finalize ---
    console.log("   Phase 3: Finalizing...");

    // Weights
    for (const key of weightKeys) {
        if (!accumulators[key]) {
            if (merged.weights[key]) continue;
            continue;
        }
        const acc = accumulators[key];
        const isOutputLayer = key.includes('_2');
        const isBias = key.startsWith('b_');

        if (isOutputLayer) {
            for (let gId = 0; gId < globalVocabSize; gId++) {
                const count = acc.counts[gId];
                if (count > 0) {
                    if (isBias) {
                        acc.data[gId] /= count;
                    } else {
                        for (let h = 0; h < hiddenSize; h++) {
                            acc.data[h * globalVocabSize + gId] /= count;
                        }
                    }
                }
            }
        } else {
            const count = acc.counts[0];
            if (count > 0) {
                for (let k = 0; k < acc.data.length; k++) acc.data[k] /= count;
            }
        }
        merged.weights[key] = Array.from(acc.data);

        // Memory Optimization: Clear accumulator data after transferring to merged
        if (global.gc) {
            acc.data = null;
            acc.counts = null;
            global.gc();
        }
    }

    // Semantics
    const semAcc = accumulators['semantic'];
    const finalSem = {};
    for (let gId = 0; gId < globalVocabSize; gId++) {
        const count = semAcc.counts[gId];
        if (count > 0) {
            const arr = new Float32Array(embeddingDim);
            const offset = gId * embeddingDim;
            for (let d = 0; d < embeddingDim; d++) arr[d] = semAcc.data[offset + d] / count;
            finalSem[gId] = Array.from(arr);
        }
    }
    merged.semanticEmbeddings = finalSem;

    // --- 5. Sanity Check ---
    console.log("   Phase 4: Sanity Check...");
    let zeroCount = 0;
    let totalParams = 0;
    for (const key in merged.weights) {
        const w = merged.weights[key];
        totalParams += w.length;
        const isBias = key.startsWith('b_') || key.startsWith('b'); // <--- Fixed definition
        for (let i = 0; i < w.length; i++) {
            if (w[i] === 0) zeroCount++;
            if (isNaN(w[i])) {
                console.warn(`      ⚠️  Found NaN in weight: ${key}`);
                w[i] = 0; // Emergency fix
            }
            // Bias clamping for stability (helps prevent "math salad")
            if (isBias) {
                w[i] = Math.max(-8, Math.min(8, w[i]));
            }
        }
    }
    const zeroPct = (zeroCount / totalParams) * 100;
    console.log(`      Merge complete. Zero density: ${zeroPct.toFixed(2)}%`);
    if (zeroPct > 90) console.warn("      ⚠️  WARNING: High zero density! Weights might not have merged correctly.");

    return merged;
}

/**
 * Generic merge for simple weight-based checkpoints (Latent, Grammar, etc.)
 * Preserves config scalars from the first checkpoint, averages weight arrays.
 */
export async function mergeSimpleCheckpoints(checkpoints) {
    if (checkpoints.length === 0) return null;
    let accumulator = null;
    let configTemplate = null; // Store config values from first checkpoint
    let count = 0;

    for (const cpPath of checkpoints) {
        let cp;
        try {
            cp = JSON.parse(await fs.readFile(cpPath, 'utf8'));
        } catch (e) { continue; }

        if (!accumulator) {
            accumulator = JSON.parse(JSON.stringify(cp));
            configTemplate = extractConfigValues(cp); // Save config scalars
            count = 1;
        } else {
            recursiveAdd(accumulator, cp);
            count++;
        }
        cp = null;
        if (global.gc) global.gc();
    }

    if (count > 1) {
        recursiveDiv(accumulator, count);
        // Restore config values from first checkpoint
        if (configTemplate) {
            restoreConfigValues(accumulator, configTemplate);
        }
    }
    return accumulator;
}

/**
 * Extract config scalars from checkpoint (to preserve them)
 */
function extractConfigValues(obj, path = '') {
    const configs = {};
    for (const key in obj) {
        const fullPath = path ? `${path}.${key}` : key;
        if (key === 'version' || key.includes('id') || key.includes('map')) {
            configs[fullPath] = obj[key];
        } else if (typeof obj[key] === 'number') {
            configs[fullPath] = obj[key];
        } else if (typeof obj[key] === 'object' && obj[key] !== null && !Array.isArray(obj[key])) {
            Object.assign(configs, extractConfigValues(obj[key], fullPath));
        }
    }
    return configs;
}

/**
 * Restore config scalars from template
 */
function restoreConfigValues(obj, configs, path = '') {
    for (const key in obj) {
        const fullPath = path ? `${path}.${key}` : key;
        if (fullPath in configs) {
            obj[key] = configs[fullPath];
        } else if (typeof obj[key] === 'object' && obj[key] !== null && !Array.isArray(obj[key])) {
            restoreConfigValues(obj[key], configs, fullPath);
        }
    }
}

function recursiveAdd(target, source) {
    for (const key in target) {
        if (key.includes('id') || key.includes('word') || key.includes('map') || key === 'version') {
            // UNION MAPS: Take value from Newer checkpoint if target doesn't have it
            if (target[key] === undefined || target[key] === null) target[key] = source[key];
            continue;
        }

        if (typeof target[key] === 'number' && typeof source[key] === 'number') {
            target[key] += source[key];
        }
        else if (Array.isArray(target[key]) && Array.isArray(source[key])) {
            // ONLY average if sizes match (likely weights)
            if (target[key].length === source[key].length) {
                for (let i = 0; i < target[key].length; i++) {
                    if (typeof target[key][i] === 'number') target[key][i] += (source[key][i] || 0);
                }
            }
        } else if (typeof target[key] === 'object' && target[key] !== null && source[key]) {
            recursiveAdd(target[key], source[key]);
        }
    }
}

function recursiveDiv(target, count) {
    for (const key in target) {
        if (typeof target[key] === 'number') {
            target[key] /= count; // Will be overwritten by template restoration
        }
        else if (Array.isArray(target[key])) {
            for (let i = 0; i < target[key].length; i++) if (typeof target[key][i] === 'number') target[key][i] /= count;
        } else if (typeof target[key] === 'object') {
            if (!key.includes('metadata')) recursiveDiv(target[key], count);
        }
    }
}
