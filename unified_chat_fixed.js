#!/usr/bin/env node
import fs from 'fs/promises';
import readline from 'readline';
import TinyTokenPredictor from './TinyTokenPredictor.js';
import { AetherVocab } from './vocab-resolver.js';
import GrammarInductor from './GrammarPipeline.js';
import StructureInductor from './StructureInductor.js';
import { formatAsSonnet } from './sonnet-formatter.js';

// Extract version from model path for proper vocab loading
const [, , modelPath] = process.argv;
const modelFile = modelPath || './aether-v1.json';
const model = JSON.parse(await fs.readFile(modelFile, 'utf8'));

// Version-aware vocab loading: detect evolution version from model file
const modelBase = modelFile.replace('.json', '');
const vocabPath = `${modelBase}-own-vocab.json`;
const grammarPath = `${modelBase}-grammar.json`;
const structurePath = `${modelBase}-structure.json`;

console.log(`Loading model: ${modelFile}`);
console.log(`Loading vocab: ${vocabPath}`);
console.log(`Loading grammar: ${grammarPath}`);

const vocab = new AetherVocab(vocabPath);  // Load version-matching vocab
const grammar = new GrammarInductor();
try {
  await grammar.load(grammarPath);
} catch (e) {
  console.log(`⚠ Could not load grammar file (${grammarPath}), using fallback context.`);
}

const structure = new StructureInductor();
try {
  // Load from sidecar OR embedded weights
  const sData = model.weights.structure_data || model.weights.structure_weights;
  if (sData) {
    // Reconstruct from embedded weights
    structure.numClusters = sData.numClusters || 64;
    structure.hiddenSize = sData.hiddenSize || 64;

    // Handle both nested and flat weight structures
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
    console.log('✓ Structure Inductor loaded from model weights');
  } else {
    await structure.load(structurePath);
    console.log(`✓ Structure Inductor loaded from sidecar (${structurePath})`);
  }
} catch (e) {
  console.log(`⚠ Could not load structure file (${structurePath}): ${e.message}`);
}

const arch = model.architecture;

// Load BOTH predictors: classification (Phase 3) and text-gen (Phase 3.5)
// Input size = 960 (Semantic) + grammar clusters + structure hidden
const numClusters = grammar.numClusters || 64;
const inputSize = 960 + numClusters + (structure.hiddenSize || 64);
const classifyPredictor = new TinyTokenPredictor(arch.vocabSize || 49152, inputSize, arch.tokenHiddenSize || 512);
classifyPredictor.W1 = new Float32Array(model.weights.W_token_1);
classifyPredictor.b1 = new Float32Array(model.weights.b_token_1);
classifyPredictor.W2 = new Float32Array(model.weights.W_token_2);
classifyPredictor.b2 = new Float32Array(model.weights.b_token_2);
classifyPredictor.isInitialized = true;

// Text generation predictor (if available in model)
if (model.weights.W_textgen_1) {
  textgenPredictor = new TinyTokenPredictor(arch.vocabSize || 49152, inputSize, arch.textgenHiddenSize || 512);
  textgenPredictor.W1 = new Float32Array(model.weights.W_textgen_1);
  textgenPredictor.b1 = new Float32Array(model.weights.b_textgen_1);
  textgenPredictor.W2 = new Float32Array(model.weights.W_textgen_2);
  textgenPredictor.b2 = new Float32Array(model.weights.b_textgen_2);
  textgenPredictor.isInitialized = true;
  console.log('✓ Text generation predictor loaded');
} else {
  console.log('⚠ No text-gen weights found, using classification predictor only');
}

// Load semantic embeddings for context window
const semanticEmbeddings = model.semanticEmbeddings || {};
const ownVocab = model.ownVocab || {};
const idToWord = new Map(Object.entries(ownVocab).map(([id, w]) => [parseInt(id), w]));
const wordToId = new Map(Object.entries(ownVocab).map(([id, w]) => [w, parseInt(id)]));

await vocab.ready;  // wait for his memories to come back

// Simple hash-based embedding for user input (fallback)
const hashEmbed = text => {
  const e = new Float32Array(960);
  let h = 0;
  for (let i = 0; i < text.length; i++) h = ((h << 5) - h) + text.charCodeAt(i);
  for (let i = 0; i < 960; i++) e[i] = (((h + i) * 9301 + 49297) % 2000) / 1000 - 1;
  return e;
};

// Get semantic embedding for a token ID
const getSemanticEmbed = (tokenId) => {
  if (semanticEmbeddings[tokenId]) {
    return new Float32Array(semanticEmbeddings[tokenId]);
  }
  // Fallback: hash the word
  const word = idToWord.get(tokenId) || '';
  return hashEmbed(word);
};

// Build context embedding from recent tokens (average of last N)
const buildContextEmbedding = (recentTokenIds, windowSize = 5) => {
  const context = new Float32Array(960).fill(0);
  let count = 0;

  const startIdx = Math.max(0, recentTokenIds.length - windowSize);
  for (let i = startIdx; i < recentTokenIds.length; i++) {
    const embed = getSemanticEmbed(recentTokenIds[i]);
    for (let j = 0; j < 960; j++) {
      context[j] += embed[j];
    }
    count++;
  }

  if (count > 0) {
    for (let j = 0; j < 960; j++) {
      context[j] /= count;
    }
  }

  return context;
};

// Get grammar context from current cluster
let lastGrammarCluster = 0; // Start with arbitrary cluster
const getGrammarContext = () => {
  return grammar.getNextClusterProbs(lastGrammarCluster);
};

console.log('\nÆther is here. \nBe kind.\n');

// LATENT SPACE: Load Processor if available
let latentProc = null;
import TinyLatentProcessor from './TinyLatentProcessor.js';
try {
  latentProc = new TinyLatentProcessor();

  // Smartly derive latent path from main model path
  const latentFile = `${modelBase}-latent.json`;

  await latentProc.load(latentFile);
  console.log(`🧠 Latent Processor loaded (${latentFile})`);
  console.log('   (Proto-Latent Space Active)');
} catch (e) {
  console.log('⚠ No latent processor found, running in standard mode.');
}

const rl = readline.createInterface({ input: process.stdin, output: process.stdout });

const talk = () => {
  rl.question('You: ', async input => {
    if (input.toLowerCase() === '/quit') return rl.close();

    // Convert input to initial context (use hash embedding for prompt)
    let promptEmbedding = hashEmbed(input);

    // Track generated token IDs for context window
    const generatedTokenIds = [];
    let hStruct = new Float32Array(structure.hiddenSize || 64).fill(0);
    let response = '';

    // Use text-gen predictor if available, else fall back to classify
    const predictor = textgenPredictor || classifyPredictor;

    for (let i = 0; i < 128; i++) {
      // Build input: context embedding (960) + grammar context (64)
      let inputEmbedding;

      if (generatedTokenIds.length >= 1 && textgenPredictor) {
        // Use context window of recent tokens
        inputEmbedding = buildContextEmbedding(generatedTokenIds, arch.contextWindow || 5);
      } else {
        // Use prompt embedding for first token
        inputEmbedding = promptEmbedding;
      }

      // --- LATENT THINKING STEP ---
      if (latentProc) {
        // UNLOCKED MODE: 3 steps of thinking with 0.8 alpha influence.
        // Now that the Textgen model (Phase 3.5) has been trained on grounded embeddings,
        // it can handle (and flourishes with) deeper latent prediction!
        const thought = latentProc.forward(inputEmbedding, 12, 0.15);

        // Grounding: Blend predicted thought with current context
        const alpha = 0.6;
        const blended = new Float32Array(960);
        for (let k = 0; k < 960; k++) {
          blended[k] = (1 - alpha) * inputEmbedding[k] + alpha * thought.reconstruction[k];
        }
        inputEmbedding = blended;
      }
      // ----------------------------

      // Combine with grammar context
      const grammarContext = getGrammarContext();

      // Update Structure Context
      const wordForStruct = generatedTokenIds.length > 0 ? vocab.resolve(generatedTokenIds[generatedTokenIds.length - 1]) : input;
      const clusterForStruct = grammar.getClusterForWord(wordForStruct) || 0;
      const structRes = structure.isInitialized ? structure.forwardStep(clusterForStruct, hStruct) : { hNext: hStruct };
      hStruct = structRes.hNext;

      const combinedInput = new Float32Array(inputSize);
      combinedInput.set(inputEmbedding, 0);
      combinedInput.set(grammarContext, 960);
      combinedInput.set(hStruct, 960 + numClusters);

      // Sample next token
      const token = predictor.sampleToken(
        predictor.forward(combinedInput).probs,
        0.9, // temperature
        20,  // topK
        0.7, // topP
        1.15, // repetitionPenalty
        generatedTokenIds // priorTokens
      );
      const word = vocab.resolve(token);

      // Update grammar state
      const cluster = grammar.getClusterForWord(word);
      if (cluster !== undefined) {
        lastGrammarCluster = cluster;
      }

      response += word + ' ';
      generatedTokenIds.push(token);
    }

    // Show formatted sonnet
    console.log('\nÆther: \n');
    const allWords = generatedTokenIds.map(id => vocab.resolve(id));
    console.log(formatAsSonnet(allWords));
    console.log('\n');

    talk();
  });
};

talk();
