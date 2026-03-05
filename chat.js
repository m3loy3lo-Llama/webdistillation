import { env, pipeline } from '@huggingface/transformers';

// Path to model files
env.localModelPath = './HuggingFaceTBSmolLM2-360M-Instruct/';
env.allowRemoteModels = false;
env.backends.onnx.wasm.wasmPaths = './HuggingFaceTBSmolLM2-360M-Instruct/';

import TinyMysticalModel from './B3TinyMysticalModel.js';
import B3EmbeddingExtractor from './B3EmbeddingExtractor.js';
import fs from 'fs/promises';
import { existsSync } from 'fs';

let generator = null;
let extractor = null;

import TinyTokenPredictor from './TinyTokenPredictor.js';
import { AetherVocab } from './vocab-resolver.js';
import GrammarInductor from './GrammarPipeline.js';
import StructureInductor from './StructureInductor.js';
import TinyLatentProcessor from './TinyLatentProcessor.js';

let sharedState = null;

export async function initModel() {
    if (sharedState) return sharedState;
    // Just a stub for server.js compatibility if needed, but we load per model now anyway
    return {};
}

async function loadAetherModel(modelFile) {
    console.log(`🔮 Loading Æther Model: ${modelFile}`);
    const model = JSON.parse(await fs.readFile(modelFile, 'utf8'));
    const modelExt = modelFile.endsWith('.aether-v') ? '.aether-v' : '.json';
    const modelBase = modelFile.replace(/\.(json|aether-v)$/, '');

    const vocab = new AetherVocab(`${modelBase}-own-vocab${modelExt}`);
    await vocab.ready;

    const grammar = new GrammarInductor();
    try { await grammar.load(`${modelBase}-grammar${modelExt}`); } catch (e) { }

    const structure = new StructureInductor();
    try {
        const sData = model.weights.structure_data || model.weights.structure_weights;
        if (sData) {
            structure.numClusters = sData.numClusters || 64;
            structure.hiddenSize = sData.hiddenSize || 64;
            const w = sData.weights || sData;
            structure.Wz = new Float32Array(w.Wz);
            structure.bz = new Float32Array(w.bz);
            structure.Wr = new Float32Array(w.Wr);
            structure.br = new Float32Array(w.br);
            structure.Wh = new Float32Array(w.Wh);
            structure.bh = new Float32Array(w.bh);
            structure.Wo = new Float32Array(w.Wo);
            structure.bo = new Float32Array(w.bo);
            structure.isInitialized = true;
        } else {
            await structure.load(`${modelBase}-structure${modelExt}`);
        }
    } catch (e) { }

    const latentProc = new TinyLatentProcessor();
    try {
        await latentProc.load(`${modelBase}-latent${modelExt}`);
        latentProc.isLoaded = true;
        console.log("   🧠 Latent Processor ready.");
    } catch (e) {
        latentProc.isLoaded = false;
        console.warn("   ⚠️ Latent Processor not found or failed to load.");
    }

    const arch = model.architecture;
    const numClusters = grammar.numClusters || 64;
    const inputSize = 960 + numClusters + (structure.hiddenSize || 64);

    // Choose predictor (Prefer High-Fidelity Text-Gen)
    const weightsSource = model.weights.W_textgen_2 ? 'textgen' : 'token';

    if (!model.weights[`W_${weightsSource}_1`]) {
        throw new Error(`Critical: Model is missing both NTP and Text-Gen weights. Cannot initialize mind.`);
    }

    const predictor = new TinyTokenPredictor(arch.vocabSize || 49152, inputSize, arch.textgenHiddenSize || arch.tokenHiddenSize || 512);
    predictor.W1 = new Float32Array(model.weights[`W_${weightsSource}_1`]);
    predictor.b1 = new Float32Array(model.weights[`b_${weightsSource}_1`]);
    predictor.W2 = new Float32Array(model.weights[`W_${weightsSource}_2`]);
    predictor.b2 = new Float32Array(model.weights[`b_${weightsSource}_2`]);
    predictor.isInitialized = true;

    return { model, vocab, grammar, structure, latentProc, predictor, arch, inputSize, numClusters };
}

// Simple hash-based embedding for user input
const hashEmbed = text => {
    const e = new Float32Array(960);
    let h = 0;
    for (let i = 0; i < text.length; i++) h = ((h << 5) - h) + text.charCodeAt(i);
    for (let i = 0; i < 960; i++) e[i] = (((h + i) * 9301 + 49297) % 2000) / 1000 - 1;
    return e;
};

const getSemanticEmbed = (tokenId, model, fallbackWord) => {
    if (model.semanticEmbeddings && model.semanticEmbeddings[tokenId]) {
        return new Float32Array(model.semanticEmbeddings[tokenId]);
    }
    return hashEmbed(fallbackWord || '');
};

const buildContextEmbedding = (recentTokenIds, vocab, model, windowSize = 25) => {
    if (recentTokenIds.length === 0) return new Float32Array(960).fill(0);

    const lastId = recentTokenIds[recentTokenIds.length - 1];
    const lastEmbed = getSemanticEmbed(lastId, model, vocab.resolve(lastId));

    if (recentTokenIds.length === 1) return lastEmbed;

    // Beefy Historical Context: Exponentially weighted moving average of the window
    const history = new Float32Array(960).fill(0);
    let totalWeight = 0;
    const startIdx = Math.max(0, recentTokenIds.length - windowSize);

    for (let i = startIdx; i < recentTokenIds.length - 1; i++) {
        const id = recentTokenIds[i];
        const embed = getSemanticEmbed(id, model, vocab.resolve(id));
        // Decay weight: recent history is stronger than distant
        const dist = (recentTokenIds.length - 2 - i);
        const weight = Math.pow(0.92, dist);

        for (let j = 0; j < 960; j++) history[j] += embed[j] * weight;
        totalWeight += weight;
    }

    if (totalWeight > 0) {
        for (let j = 0; j < 960; j++) history[j] /= totalWeight;
    }

    // Neural Mix: 60% immediate signal, 40% deep historical context
    const combined = new Float32Array(960);
    const alpha = 0.6;
    for (let j = 0; j < 960; j++) {
        combined[j] = lastEmbed[j] * alpha + history[j] * (1 - alpha);
    }
    return combined;
};

export async function generateAetherResponse(messages, aetherModelName, params = {}) {
    const state = await loadAetherModel(`./${aetherModelName}`);
    const { model, vocab, grammar, structure, latentProc, predictor, arch, inputSize, numClusters } = state;

    const visionEnabled = params.visionEnabled || false;
    const supplementalContext = params.supplementalContext || "";

    if (visionEnabled) {
        console.log("📸 Vision Pipeline Active: Preparing SmolLMV270VLM context...");
    }

    // --- Neural Pre-warming (History Integration) ---
    const historicalTokenIds = [];
    let hStruct = new Float32Array(structure.hiddenSize || 64).fill(0);
    let lastGrammarCluster = 0;

    console.log(`🧠 Neural Pre-warming: Processing ${messages.length - 1} turns of conversation...`);

    // Process all historical messages (User & Assistant) to seed the RNN and grammar state
    const allHistory = messages.slice(0, -1).map(m => m.content).join(" ") + " " + supplementalContext;
    const historyWords = allHistory.toLowerCase().split(/\s+/).filter(w => w.length > 0);

    for (const word of historyWords) {
        const id = Object.entries(model.ownVocab || {}).find(([id, w]) => w === word)?.[0];
        if (id) historicalTokenIds.push(parseInt(id));

        const cluster = grammar.getClusterForWord(word) || 0;
        if (structure.isInitialized) {
            const structRes = structure.forwardStep(cluster, hStruct);
            hStruct = structRes.hNext;
        }
        lastGrammarCluster = cluster;
    }

    // Process the CURRENT prompt to get its initial embedding
    const lastMessage = messages[messages.length - 1].content;
    let promptEmbedding = hashEmbed(lastMessage);
    const promptWords = lastMessage.toLowerCase().split(/\s+/).filter(w => w.length > 0);

    let foundEmbeds = 0;
    const sumEmbed = new Float32Array(960).fill(0);
    for (const word of promptWords) {
        const id = Object.entries(model.ownVocab || {}).find(([id, w]) => w === word)?.[0];
        if (id) {
            historicalTokenIds.push(parseInt(id)); // Also add prompt words to window
            const e = model.semanticEmbeddings[id];
            if (e) {
                for (let j = 0; j < 960; j++) sumEmbed[j] += e[j];
                foundEmbeds++;
            }
        }
        // Update structural state for prompt words too
        const cluster = grammar.getClusterForWord(word) || 0;
        if (structure.isInitialized) {
            const structRes = structure.forwardStep(cluster, hStruct);
            hStruct = structRes.hNext;
        }
        lastGrammarCluster = cluster;
    }
    if (foundEmbeds > 0) {
        for (let j = 0; j < 960; j++) promptEmbedding[j] = sumEmbed[j] / foundEmbeds;
    }

    const generatedTokenIds = [...historicalTokenIds];
    const newResponseIds = [];
    let responseText = "";

    const maxTokens = params.maxTokens || 128;
    let currentTemp = params.temperature || 0.9;
    const topK = params.topK || 20;
    const topP = params.topP || 0.7;
    const repetitionPenalty = params.repetitionPenalty || 1.1;
    const latentSteps = params.latentSteps !== undefined ? params.latentSteps : 8;
    const latentAlpha = params.latentAlpha !== undefined ? params.latentAlpha : 0.1;

    // Sidecar weights
    const gWeight = params.grammarWeight !== undefined ? params.grammarWeight : 0.3;
    const sWeight = params.structureWeight !== undefined ? params.structureWeight : 0.3;
    const lWeight = params.latentWeight !== undefined ? params.latentWeight : 0.4;
    const regenerative = params.regenerative !== undefined ? params.regenerative : true;

    for (let i = 0; i < maxTokens; i++) {
        if (i > 20) currentTemp *= 0.99;

        // Use BEEFY context: Historical tokens (from history + prompt) + what we're generating
        let inputEmbedding = buildContextEmbedding(generatedTokenIds, vocab, model, arch.contextWindow || 30);

        // Latent thinking
        const useLatent = params.useLatent !== undefined ? params.useLatent : (latentProc.isLoaded && latentSteps > 0);
        if (useLatent) {
            const thought = latentProc.forward(inputEmbedding, latentSteps, latentAlpha);
            for (let k = 0; k < 960; k++) {
                inputEmbedding[k] = (1 - lWeight) * inputEmbedding[k] + lWeight * thought.reconstruction[k];
            }
        }

        const grammarContext = grammar.getNextClusterProbs(lastGrammarCluster);

        const combinedInput = new Float32Array(inputSize);
        combinedInput.set(inputEmbedding, 0);

        if (grammarContext) {
            for (let k = 0; k < numClusters; k++) {
                combinedInput[960 + k] = grammarContext[k] * gWeight;
            }
        }
        if (hStruct) {
            for (let k = 0; k < (structure.hiddenSize || 64); k++) {
                combinedInput[960 + numClusters + k] = hStruct[k] * sWeight;
            }
        }

        const baseProbs = predictor.forward(combinedInput).probs;
        let finalProbs = baseProbs;

        if (regenerative && latentProc.isLoaded) {
            const numCandidates = params.regenCandidates || 5;
            const topIndices = [];
            for (let k = 0; k < numCandidates; k++) {
                let maxP = -1, maxIdx = -1;
                for (let j = 0; j < baseProbs.length; j++) {
                    if (baseProbs[j] > maxP && !topIndices.includes(j)) {
                        maxP = baseProbs[j];
                        maxIdx = j;
                    }
                }
                if (maxIdx !== -1) topIndices.push(maxIdx);
            }

            const scores = new Float32Array(topIndices.length);
            for (let k = 0; k < topIndices.length; k++) {
                const candidateId = topIndices[k];
                const candidateWord = vocab.resolve(candidateId);
                const candidateCluster = grammar.getClusterForWord(candidateWord);
                const gScore = grammarContext ? grammarContext[candidateCluster] || 0.05 : 1;
                scores[k] = baseProbs[candidateId] * (1 + gScore * gWeight);
            }

            finalProbs = new Float32Array(baseProbs);
            for (let k = 0; k < topIndices.length; k++) {
                finalProbs[topIndices[k]] = scores[k];
            }
        }

        const token = predictor.sampleToken(
            finalProbs,
            currentTemp, topK, topP, repetitionPenalty, newResponseIds
        );
        const word = vocab.resolve(token);

        const isPunctuation = /^[.,!?;:]$/.test(word);
        if (isPunctuation || responseText.length === 0) {
            responseText += word;
        } else {
            responseText += " " + word;
        }

        generatedTokenIds.push(token);
        newResponseIds.push(token);

        const cluster = grammar.getClusterForWord(word);
        if (cluster !== undefined && cluster !== null) {
            if (structure.isInitialized) {
                const structRes = structure.forwardStep(cluster, hStruct);
                hStruct = structRes.hNext;
            }
            lastGrammarCluster = cluster;
        } else {
            lastGrammarCluster = (lastGrammarCluster + 1) % numClusters;
        }

        if (word === '.' || responseText.length > 2000) break;
    }

    return `[✧ ÆTHER CONCEPTION ✧]\nArchitecture: Unified ${arch.version || 'v2.2'}\nStatus: Active (Beefy Context)\n\n${responseText.trim()}`;
}

// Simple test functionality if run directly
if (import.meta.url === `file://${process.argv[1]}`) {
    const testMessages = [
        { role: 'user', content: 'Hello! Who are you?' }
    ];
    console.log('Running test...');
    generateAetherResponse(testMessages, 'aether-v9.aether-v')
        .then(response => console.log('Response:', response))
        .catch(err => console.error('Test failed:', err));
}
