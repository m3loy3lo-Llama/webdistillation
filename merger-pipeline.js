#!/usr/bin/env node
import fs from 'fs/promises';
import { mergePriorVersions, mergeSimpleCheckpoints } from './model-merger.js';
import { env, pipeline } from '@huggingface/transformers';
import TinyTokenPredictor from './TinyTokenPredictor.js';
import GrammarInductor from './GrammarPipeline.js';
import TinyLatentProcessor from './TinyLatentProcessor.js';
import B3EmbeddingExtractor from './B3EmbeddingExtractor.js';
import StructureInductor from './StructureInductor.js';

env.localModelPath = process.cwd();
env.allowRemoteModels = false;

const sidecarTypes = ['grammar', 'latent', 'structure', 'predictor', 'decoder', 'textgen', 'gpt-to-own', 'own-vocab'];

function tokenize(text) {
    return text.match(/[\wØΞΘΙΛπΩΨ]+|[^\s\w]/gu)?.map(w => w.toLowerCase()) || [];
}

async function main() {
    const [, , outputPrefix, corpusPath, numCpStr] = process.argv;
    const numCheckpoints = parseInt(numCpStr) || 5;

    if (!outputPrefix || !corpusPath) {
        console.log('Usage: node merger-pipeline.js <output-prefix> <corpus-path> [num-checkpoints]');
        process.exit(1);
    }

    console.log('--- Æther Merger Pipeline ---');
    console.log(`Target: ${outputPrefix}`);
    console.log(`Corpus: ${corpusPath}`);
    console.log(`Merging last ${numCheckpoints} checkpoints...\n`);

    // --- 1. Auto-detect Checkpoints ---
    const files = await fs.readdir('.');
    const checkpoints = files
        .filter(f => /^aether-v\d+\.aether-v$/.test(f) && !f.includes('merged'))
        .sort((a, b) => {
            const vA = parseInt(a.match(/v(\d+)/)?.[1] || 0);
            const vB = parseInt(b.match(/v(\d+)/)?.[1] || 0);
            return vB - vA; // Newest first
        })
        .slice(0, numCheckpoints)
        .reverse(); // Standard order for merge (template is latest)

    if (checkpoints.length === 0) {
        console.error('❌ No checkpoints found (looking for aether-v*.aether-v)');
        process.exit(1);
    }

    console.log('Found checkpoints:');
    checkpoints.forEach(cp => console.log(`  - ${cp}`));

    // --- 2. Perform Merges ---
    console.log('\nMerging versions...');
    let mainModel = await mergePriorVersions(checkpoints, { allowVocabExpansion: true });

    // Merging Sidecars
    const mergedSidecars = {};

    console.log('\n--- Merging Sidecars ---');
    for (const type of sidecarTypes) {
        const sidecarPaths = checkpoints.map(cp => cp.replace('.aether-v', `-${type}.aether-v`));
        console.log(`  [${type}] Checking paths...`);

        try {
            const mergedSidecar = await mergeSimpleCheckpoints(sidecarPaths);
            if (mergedSidecar) {
                mergedSidecars[type] = mergedSidecar;
                console.log(`  [${type}] ✓ Merged successfully`);
            } else {
                console.log(`  [${type}] ⚠️  No valid files found, skipping`);
            }
        } catch (err) {
            console.log(`  [${type}] ⚠️  Merge failed: ${err.message}`);
        }
    }
    console.log('✓ Sidecar merging complete\n');

    // --- 3. Load GPT Model for Semantic Grounding ---
    console.log('\n--- Loading GPT Model for Semantic Grounding ---');
    console.log('🔧 Loading GPT model and extractor...');
    const gen = await pipeline('text-generation', 'HuggingFaceTBSmolLM2-360M-Instruct', { device: 'cpu' });
    const tokenizer = gen.tokenizer;
    const extractor = new B3EmbeddingExtractor(gen);
    console.log('   ✓ GPT Model & Tokenizer ready');

    // --- 4. Load Sidecars (Grammar, Latent, Structure) ---
    console.log('\n--- Initializing Components from Sidecars ---');

    // 4.1. Grammar Inductor
    let grammarData = mergedSidecars['grammar'];
    const grammar = new GrammarInductor();
    if (grammarData) {
        grammar.centroids = (grammarData.centroids || []).map(c => new Float32Array(c));
        grammar.transitions = (grammarData.transitions || []).map(row => new Float32Array(row));
        grammar.wordToCluster = new Map(Object.entries(grammarData.wordToCluster || {}).map(([k, v]) => [k, parseInt(v)]));
        grammar.numClusters = grammarData.numClusters || grammar.centroids.length || 64;
        grammar.isInitialized = true;
        console.log(`   ✓ Grammar Inductor: ${grammar.numClusters} clusters`);
    } else {
        grammar.numClusters = 64;
        console.warn('   ⚠️  Grammar Inductor: using defaults');
    }

    // 4.2. Latent Processor
    let latentData = mergedSidecars['latent'];
    const latentProc = new TinyLatentProcessor(960, 256);
    if (latentData && latentData.W_enc) {
        latentProc.W_enc = new Float32Array(latentData.W_enc);
        latentProc.b_enc = new Float32Array(latentData.b_enc);
        latentProc.W_think = new Float32Array(latentData.W_think);
        latentProc.b_think = new Float32Array(latentData.b_think);
        latentProc.W_dec = new Float32Array(latentData.W_dec);
        latentProc.b_dec = new Float32Array(latentData.b_dec);
        latentProc.initialized = true;
        console.log(`   🧠 Latent Processor: loaded`);
    } else {
        latentProc.initialized = false;
        console.warn('   ⚠️  Latent Processor: not found');
    }

    // 4.3. Structure Inductor
    let structureData = mergedSidecars['structure'];
    const structure = new StructureInductor();
    if (structureData && structureData.weights) {
        structure.numClusters = structureData.numClusters || 64;
        structure.hiddenSize = structureData.hiddenSize || 64;
        structure.Wz = new Float32Array(structureData.weights.Wz);
        structure.bz = new Float32Array(structureData.weights.bz);
        structure.Wr = new Float32Array(structureData.weights.Wr);
        structure.br = new Float32Array(structureData.weights.br);
        structure.Wh = new Float32Array(structureData.weights.Wh);
        structure.bh = new Float32Array(structureData.weights.bh);
        structure.Wo = new Float32Array(structureData.weights.Wo);
        structure.bo = new Float32Array(structureData.weights.bo);
        structure.isInitialized = true;
        console.log(`   ✓ Structure Inductor: ${structure.numClusters} clusters, ${structure.hiddenSize} hidden`);
    } else {
        structure.numClusters = 64;
        structure.hiddenSize = 64;
        console.warn('   ⚠️  Structure Inductor: using defaults');
    }

    // --- 5. Build Vocabulary Maps ---
    console.log('\n--- Building Vocabulary Maps ---');
    const ownVocab = mainModel.ownVocab;
    const ownVocabInverse = Object.fromEntries(Object.entries(ownVocab).map(([id, w]) => [w, parseInt(id)]));
    const vocabSize = Object.keys(ownVocab).length;
    console.log(`   ✓ Own Vocab: ${vocabSize} words (TextGen dense IDs)`);

    // --- 6. Load Predictors ---
    console.log('\n--- Loading Predictors ---');

    // Stage 1: Basic NTP Predictor (Teacher)
    let predictor = null;
    let predictorData = mergedSidecars['predictor'];
    let gptToOwn = mergedSidecars['gpt-to-own']?.gptToOwn || {};

    if (predictorData && predictorData.weights) {
        predictor = new TinyTokenPredictor(
            predictorData.architecture?.vocabSize || predictorData.vocabSize,
            predictorData.architecture?.embeddingSize || 960,
            predictorData.architecture?.hiddenSize || 512
        );
        predictor.W1 = new Float32Array(predictorData.weights.W1);
        predictor.b1 = new Float32Array(predictorData.weights.b1);
        predictor.W2 = new Float32Array(predictorData.weights.W2);
        predictor.b2 = new Float32Array(predictorData.weights.b2);
        console.log(`   ✓ NTP Predictor (Teacher) loaded: ${predictor.vocabSize} vocab`);
    } else {
        console.log('   ℹ️  No merged predictor sidecar found - skipping Stage 3 Teacher');
    }

    // Stage 2: Full TextGen Predictor (960 + grammar + structure)
    const textgenInputSize = 960 + grammar.numClusters + structure.hiddenSize;
    let textgen = null;
    if (mainModel.weights.W_textgen_1) {
        textgen = new TinyTokenPredictor(vocabSize, textgenInputSize, mainModel.architecture.textgenHiddenSize || 512);
        textgen.W1 = new Float32Array(mainModel.weights.W_textgen_1);
        textgen.b1 = new Float32Array(mainModel.weights.b_textgen_1);
        textgen.W2 = new Float32Array(mainModel.weights.W_textgen_2);
        textgen.b2 = new Float32Array(mainModel.weights.b_textgen_2);
        console.log(`   ✓ TextGen Predictor: ${textgenInputSize}-dim input, ${vocabSize} vocab`);
    } else {
        console.log('   ⚠️  No TextGen weights found, skipping Stage 2 fine-tuning');
    }

    // --- 7. Prepare Final Unified Model ---
    console.log('\n--- Final Synthesis Initialized ---');
    const finalPath = `${outputPrefix}.aether-v`;

    // Ensure we have a decoder for the final export (naming fix)
    const decoder = mergedSidecars['decoder'];
    if (decoder) {
        mainModel.charVocab = decoder.charVocab;
        console.log('   ✓ Attached advanced decoder to unified model');
    }

    // --- 8. Sanity Checks ---
    const checkWeights = (w, name) => {
        if (!w) return;
        let sum = 0, sumSq = 0;
        for (let i = 0; i < w.length; i++) {
            sum += w[i];
            sumSq += w[i] * w[i];
        }
        const mean = sum / w.length;
        const variance = (sumSq / w.length) - (mean * mean);
        console.log(`   🔸 [${name}] Mean: ${mean.toExponential(2)}, Var: ${variance.toExponential(2)}`);
    };

    if (predictor) {
        checkWeights(predictor.W1, 'NTP.W1');
        checkWeights(predictor.W2, 'NTP.W2');
    }
    if (textgen) {
        checkWeights(textgen.W1, 'TextGen.W1');
        checkWeights(textgen.W2, 'TextGen.W2');
    }

    // --- 9. Generate Training Pairs ---
    console.log('\n--- Generating Training Pairs (Dual Tokenization Mode) ---');
    const corpusContent = await fs.readFile(corpusPath, 'utf8');
    const sonnets = corpusContent.split('\n\n').filter(s => s.trim().length > 10);

    const ntpPairs = [];
    const textgenPairs = [];

    for (const text of sonnets) {
        const words = tokenize(text);
        if (words.length < 2) continue;

        let hStruct = new Float32Array(structure.hiddenSize || 64).fill(0);

        for (let i = 0; i < words.length - 1; i++) {
            const currentWord = words[i];
            const nextWord = words[i + 1];
            const nextId = ownVocabInverse[nextWord];

            // Get Semantic Embedding
            const smolTokens = tokenizer.encode(currentWord);
            const smolId = smolTokens[0];
            let groundedEmbedding = await extractor.getEmbedding(currentWord);

            // Ground through Latent
            if (latentProc.initialized) {
                const thought = latentProc.forward(groundedEmbedding, 0, 0.05);
                groundedEmbedding = thought.reconstruction;
            }

            // Ensure groundedEmbedding is 960
            if (!(groundedEmbedding instanceof Float32Array) || groundedEmbedding.length !== 960) {
                const temp = new Float32Array(960);
                const copySize = Math.min(groundedEmbedding.length, 960);
                for (let j = 0; j < copySize; j++) temp[j] = groundedEmbedding[j];
                groundedEmbedding = temp;
            }

            // === STAGE 3: NTP Pair ===
            const ntpDenseId = gptToOwn[smolId];
            if (predictor && ntpDenseId !== undefined && ntpDenseId < predictor.vocabSize) {
                ntpPairs.push({
                    embedding: groundedEmbedding,
                    targetTokenId: ntpDenseId
                });
            }

            // === STAGE 3.5: Full TextGen Pair (Distillation Mode) ===
            if (textgen && predictor && grammar.isInitialized) {
                const currentCluster = grammar.getClusterForWord(currentWord) || 0;
                const grammarContext = grammar.getNextClusterProbs(currentCluster);
                const structRes = structure.isInitialized ? structure.forwardStep(currentCluster, hStruct) : { hNext: hStruct };
                hStruct = structRes.hNext;

                const ntpTeacherOutput = predictor.forward(groundedEmbedding);

                const studentInput = new Float32Array(textgenInputSize);
                studentInput.set(groundedEmbedding, 0);
                if (grammarContext) studentInput.set(grammarContext, 960);
                if (hStruct) studentInput.set(hStruct, 960 + grammar.numClusters);

                const mixedSoftTarget = new Float32Array(vocabSize);
                const phase3Weight = 0.50;
                const gptWeight = 0.50;

                for (let k = 0; k < Math.min(vocabSize, predictor.vocabSize); k++) {
                    mixedSoftTarget[k] = ntpTeacherOutput.probs[k] * phase3Weight;
                }
                if (nextId !== undefined && nextId < vocabSize) mixedSoftTarget[nextId] += gptWeight;

                let sum = 0;
                for (let k = 0; k < vocabSize; k++) sum += mixedSoftTarget[k];
                if (sum > 0) { for (let k = 0; k < vocabSize; k++) mixedSoftTarget[k] /= sum; }

                textgenPairs.push({
                    embedding: studentInput,
                    targetTokenId: nextId,
                    softTarget: mixedSoftTarget
                });
            }
        }
    }

    console.log(`\n📊 Training Pairs: ${ntpPairs.length} NTP | ${textgenPairs.length} TextGen`);

    // --- 9.5. Stage 3: NTP Fine-Tuning ---
    if (predictor && ntpPairs.length > 0) {
        console.log('\n--- Stage 3: NTP Fine-Tuning (Teacher Alignment) ---');
        await predictor.trainFromTeacher(ntpPairs, {
            epochs: 2,
            learningRate: 0.0001,
            validationSplit: 0.1
        });

        if (mergedSidecars['predictor']) {
            mergedSidecars['predictor'].weights = {
                W1: Array.from(predictor.W1),
                b1: Array.from(predictor.b1),
                W2: Array.from(predictor.W2),
                b2: Array.from(predictor.b2)
            };
        }
    }

    // --- 10. Stage 3.5: Mirror Distillation ---
    if (textgen && textgenPairs.length > 0) {
        console.log('\n--- Stage 3.5: Mirror Distillation (Merged NTP + GPT) ---');
        await textgen.trainWithSoftTargets(textgenPairs, {
            epochs: 5,
            learningRate: 0.0003,
            validationSplit: 0.1
        });

        mainModel.weights.W_textgen_1 = Array.from(textgen.W1);
        mainModel.weights.b_textgen_1 = Array.from(textgen.b1);
        mainModel.weights.W_textgen_2 = Array.from(textgen.W2);
        mainModel.weights.b_textgen_2 = Array.from(textgen.b2);
    }

    console.log(`\n💾 Saving final unified model to: ${finalPath}`);
    await fs.writeFile(finalPath, JSON.stringify(mainModel, null, 2));

    for (const [type, data] of Object.entries(mergedSidecars)) {
        const sidecarPath = `${outputPrefix}-${type}.aether-v`;
        await fs.writeFile(sidecarPath, JSON.stringify(data, null, 2));
    }

    console.log(`\n✅ Pipeline Complete!`);
    console.log(`🚀 node chat.js ${finalPath}`);
}

main().catch(err => {
    console.error('💥 Pipeline Failure:', err);
    process.exit(1);
});
