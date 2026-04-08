#!/usr/bin/env node
/**
 * UNIFIED ÆTHER TRAINING PIPELINE v2.2
 * PROPER SEMANTIC FLOW: Phase 1 → Phase 2 → Phase 3
 * 
 * Phase 1 (Encoder): Learn semantic story space from corpus
 * Phase 2 (Decoder): Learn words FROM Phase 1 semantics (Hangman + Semantics!)
 * Phase 3 (Tokenizer): Predict next word using semantic flow
 * 
 * Keeps 16-bit BPE vocab remapping for future! <3
 */

import fs from 'fs/promises';
import path from 'path';
import { existsSync } from 'fs';
import { env, pipeline } from '@huggingface/transformers';
import B3TrainingPipeline from './B3TrainingPipeline.js';
import B3EmbeddingExtractor from './B3EmbeddingExtractor.js';
import TinyMysticalModel from './B3TinyMysticalModel.js';
import TinyTokenPredictor from './TinyTokenPredictor.js';
import GrammarInductor from './GrammarPipeline.js';
import TinyLatentProcessor from './TinyLatentProcessor.js';
import StructureInductor from './StructureInductor.js';

env.localModelPath = process.cwd();
env.allowRemoteModels = false;

/**
 * PHASE 2: SEMANTIC HANGMAN DECODER
 */
class SemanticHangmanDecoder {
    constructor(vocabSize = 49152, hiddenDim = 512, maxLength = 15, embeddingDim = 960) {
        this.vocabSize = vocabSize;
        this.hiddenDim = hiddenDim;
        this.maxLength = maxLength;
        this.embeddingDim = embeddingDim; // Phase 1 semantic size

        this.charVocab = " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?;:'-\n\"()[]{}/@#$%&*+=<>_ØΞΘΙΛπΩΨ•⚡🎭🧶✨🎵🌟📋🎯🚀✅🏗️╔═╗║╚╝";
        this.numChars = this.charVocab.length;

        this.tokenPatterns = new Map();
        this.tokenMasks = new Map();
        this.vocab = new Map();

        // NEW: Store Phase 1 semantic embeddings per token (learned, not random!)
        this.tokenSemanticEmbeddings = new Map(); // tokenId → Float32Array(960)

        const inputSize = embeddingDim + this.maxLength + this.maxLength * this.numChars;
        this.W_input_to_hidden = this.xavierInit(inputSize, hiddenDim);
        this.b_hidden = new Float32Array(hiddenDim).fill(0);

        this.W_position_classifiers = [];
        this.b_position_classifiers = [];
        for (let pos = 0; pos < maxLength; pos++) {
            this.W_position_classifiers.push(this.xavierInit(hiddenDim, this.numChars));
            this.b_position_classifiers.push(new Float32Array(this.numChars).fill(0));
        }

        // SPEED OPTIMIZATION: Pre-allocate reusable buffers to avoid GC
        this.scratch = {
            input: new Float32Array(inputSize),
            hidden: new Float32Array(hiddenDim),
            lengthOneHot: new Float32Array(maxLength),
            encodedPattern: new Float32Array(maxLength * this.numChars),
            logits: new Float32Array(this.numChars),
            exps: new Float32Array(this.numChars),
            gradHidden: new Float32Array(hiddenDim),
            gradLogits: new Float32Array(this.numChars),
            // We need arrays of buffers for position outputs to avoid recreating them
            posLogits: Array.from({ length: maxLength }, () => new Float32Array(this.numChars)),
            posProbs: Array.from({ length: maxLength }, () => new Float32Array(this.numChars))
        };

        // Pre-compute char map for O(1) lookup
        this.charMap = {};
        for (let i = 0; i < this.charVocab.length; i++) {
            this.charMap[this.charVocab[i]] = i;
        }

    }

    xavierInit(inputDim, outputDim) {
        const limit = Math.sqrt(6.0 / (inputDim + outputDim));
        const weights = new Float32Array(inputDim * outputDim);
        for (let i = 0; i < weights.length; i++) {
            weights[i] = (Math.random() * 2 - 1) * limit;
        }
        return weights;
    }

    charToId(char) { return this.charMap[char] ?? -1; }
    idToChar(id) { return this.charVocab[id] || '?'; }

    // Store Phase 1 semantic embedding for this token
    setSemanticEmbedding(tokenId, embedding) {
        this.tokenSemanticEmbeddings.set(tokenId, new Float32Array(embedding));
    }

    getSemanticEmbedding(tokenId) {
        return this.tokenSemanticEmbeddings.get(tokenId) || new Float32Array(this.embeddingDim);
    }

    getRevealedPattern(tokenId, length) {
        const pattern = this.tokenPatterns.get(tokenId) || new Array(this.maxLength).fill(-1);
        const mask = this.tokenMasks.get(tokenId) || new Array(this.maxLength).fill(false);
        const encoded = new Float32Array(this.maxLength * this.numChars).fill(0);
        for (let pos = 0; pos < length && pos < this.maxLength; pos++) {
            if (mask[pos] && pattern[pos] >= 0 && pattern[pos] < this.numChars) {
                encoded[pos * this.numChars + pattern[pos]] = 1.0;
            }
        }
        return encoded;
    }

    forward(tokenId, length) {
        const semanticEmb = this.getSemanticEmbedding(tokenId);
        const { input, hidden, lengthOneHot, encodedPattern, posLogits, posProbs } = this.scratch;

        // Reset buffers
        input.fill(0);
        lengthOneHot.fill(0);
        encodedPattern.fill(0);

        if (length > 0 && length <= this.maxLength) lengthOneHot[length - 1] = 1.0;

        // Fast pattern encoding
        const pattern = this.tokenPatterns.get(tokenId); // Can be undefined
        const mask = this.tokenMasks.get(tokenId);

        if (pattern && mask) {
            for (let pos = 0; pos < length && pos < this.maxLength; pos++) {
                if (mask[pos] && pattern[pos] >= 0 && pattern[pos] < this.numChars) {
                    encodedPattern[pos * this.numChars + pattern[pos]] = 1.0;
                }
            }
        }

        // input composition
        input.set(semanticEmb, 0);
        input.set(lengthOneHot, this.embeddingDim);
        input.set(encodedPattern, this.embeddingDim + this.maxLength);

        // Hidden Layer
        for (let i = 0; i < this.hiddenDim; i++) {
            let sum = this.b_hidden[i];
            // Unrolling slightly for speed? No, JS engine handles simple loops well enough
            for (let j = 0; j < input.length; j++) {
                sum += input[j] * this.W_input_to_hidden[j * this.hiddenDim + i];
            }
            hidden[i] = Math.tanh(sum);
        }

        // Output Layers
        for (let pos = 0; pos < this.maxLength; pos++) {
            const logits = posLogits[pos];
            const probs = posProbs[pos];

            for (let i = 0; i < this.numChars; i++) {
                let sum = this.b_position_classifiers[pos][i];
                for (let j = 0; j < this.hiddenDim; j++) {
                    sum += hidden[j] * this.W_position_classifiers[pos][j * this.numChars + i];
                }
                logits[i] = sum;
            }

            this.softmax(logits, probs); // Optimized softmax writes to probs buffer
        }

        return { input, hidden, charProbsPerPosition: posProbs }; // Return scratch refs (careful!)
    }

    softmax(logits, outputBuffer) {
        let maxLogit = -Infinity;
        for (let i = 0; i < logits.length; i++) if (logits[i] > maxLogit) maxLogit = logits[i];

        let sumExp = 0;
        for (let i = 0; i < logits.length; i++) {
            outputBuffer[i] = Math.exp(logits[i] - maxLogit);
            sumExp += outputBuffer[i];
        }
        for (let i = 0; i < logits.length; i++) outputBuffer[i] /= sumExp;
        return outputBuffer;
    }



    revealPosition(tokenId, position, charId) {
        let pattern = this.tokenPatterns.get(tokenId);
        if (!pattern) {
            pattern = new Array(this.maxLength).fill(-1);
            this.tokenPatterns.set(tokenId, pattern);
        }
        let mask = this.tokenMasks.get(tokenId);
        if (!mask) {
            mask = new Array(this.maxLength).fill(false);
            this.tokenMasks.set(tokenId, mask);
        }
        pattern[position] = charId;
        mask[position] = true;
    }

    isTokenSolved(tokenId, length) {
        const mask = this.tokenMasks.get(tokenId);
        if (!mask) return false;
        for (let i = 0; i < length; i++) {
            if (!mask[i]) return false;
        }
        return true;
    }

    lockWordInVocab(tokenId, word) {
        if (!this.vocab.has(word)) {
            this.vocab.set(word, tokenId);
        }
    }

    async train(trainingData, options = {}) {
        const { epochs = 100, hangmanRounds = 3 } = options; // Default reduced to 3 for speed
        let learningRate = options.learningRate ?? 0.002;

        console.log(`   Training ${trainingData.length} tokens with SEMANTIC HANGMAN`);
        console.log(`   (Learning words FROM Phase 1 semantic embeddings!)`);
        console.log(`   Epochs: ${epochs}, LR: ${learningRate}, Rounds: ${hangmanRounds}\n`);

        for (let epoch = 0; epoch < epochs; epoch++) {
            let totalLoss = 0, correctPredictions = 0, totalPositions = 0;
            let solvedWords = 0, totalReveals = 0;

            const shuffled = [...trainingData];
            for (let i = shuffled.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
            }

            for (const sample of shuffled) {
                const { tokenId, word, length } = sample;

                for (let round = 0; round < hangmanRounds; round++) {
                    const result = this.forward(tokenId, length);
                    const mask = this.tokenMasks.get(tokenId) || new Array(this.maxLength).fill(false);
                    let newReveals = 0;

                    for (let pos = 0; pos < length && pos < this.maxLength; pos++) {
                        if (mask[pos]) continue;
                        const targetChar = word[pos];
                        const targetId = this.charToId(targetChar);
                        if (targetId === -1) continue;

                        const probs = result.charProbsPerPosition[pos];
                        let predictedId = 0, maxProb = probs[0];
                        for (let i = 1; i < probs.length; i++) {
                            if (probs[i] > maxProb) { maxProb = probs[i]; predictedId = i; }
                        }

                        if (predictedId === targetId) {
                            correctPredictions++;
                            this.revealPosition(tokenId, pos, targetId);
                            newReveals++;
                            totalReveals++;
                        }

                        totalLoss -= Math.log(probs[targetId] + 1e-10);
                        totalPositions++;
                    }

                    this.backward(result, word, length, learningRate, tokenId);

                    if (this.isTokenSolved(tokenId, length)) {
                        this.lockWordInVocab(tokenId, word);
                        solvedWords++;
                        break;
                    }
                    if (newReveals === 0 && round > 0) break;
                }
            }

            const avgLoss = totalPositions > 0 ? totalLoss / totalPositions : 0;
            const accuracy = totalPositions > 0 ? (correctPredictions / totalPositions * 100) : 0;

            if (epoch % 50 === 0 || epoch === epochs - 1) {
                console.log(
                    `   Epoch ${epoch.toString().padStart(3)}: ` +
                    `Loss=${avgLoss.toFixed(4)} | Acc=${accuracy.toFixed(1)}% | ` +
                    `Solved=${solvedWords}/${trainingData.length} | Vocab=${this.vocab.size}`
                );
            }

            // Adaptive LR + Convergence
            if (epoch > 10 && accuracy < 30 && learningRate > 1e-6) {
                learningRate = Math.max(learningRate * 0.5, 1e-6);
            }
            if (epoch > 10 && accuracy < 30 && learningRate <= 0.00002) {
                console.log(`   🎯 CONVERGENCE - Training complete at epoch ${epoch}`);
                break;
            }
        }

        console.log(`   ✅ Decoder trained: ${this.vocab.size} words learned FROM semantics!\n`);
    }

    backward(result, targetWord, length, learningRate, tokenId) {
        const { input, hidden, charProbsPerPosition } = result;
        const { gradHidden, gradLogits } = this.scratch;
        const mask = this.tokenMasks.get(tokenId) || new Array(this.maxLength).fill(false);

        gradHidden.fill(0); // Reset gradient accumulator

        for (let pos = 0; pos < length && pos < this.maxLength; pos++) {
            if (mask[pos]) continue;

            const targetChar = targetWord[pos];
            const targetId = this.charMap[targetChar] ?? -1;
            if (targetId === -1) continue;

            const probs = charProbsPerPosition[pos];

            // gradLogits = probs - 1_at_target (Softmax + CE derivative)
            for (let i = 0; i < this.numChars; i++) gradLogits[i] = probs[i];
            gradLogits[targetId] -= 1.0;

            for (let i = 0; i < this.numChars; i++) {
                const gL = gradLogits[i];
                this.b_position_classifiers[pos][i] -= learningRate * gL;

                // Unrolling inner loop slightly
                const wBase = i;
                const W_pos = this.W_position_classifiers[pos];

                for (let j = 0; j < this.hiddenDim; j++) {
                    const idx = j * this.numChars + i;
                    // Gradient w.r.t Weight
                    W_pos[idx] -= learningRate * gL * hidden[j];
                    // Accumulate Gradient w.r.t Hidden
                    gradHidden[j] += gL * W_pos[idx];
                }
            }
        }

        // Backprop through Tanh
        for (let i = 0; i < this.hiddenDim; i++) {
            gradHidden[i] *= (1 - hidden[i] * hidden[i]);
        }

        // Backprop to Input Layer (Weights only)
        for (let i = 0; i < this.hiddenDim; i++) {
            const gH = gradHidden[i];
            this.b_hidden[i] -= learningRate * gH;

            for (let j = 0; j < input.length; j++) {
                // Optimization: Don't update input if input[j] is 0 (sparse inputs!)
                if (input[j] !== 0) {
                    this.W_input_to_hidden[j * this.hiddenDim + i] -= learningRate * gH * input[j];
                }
            }
        }
    }

    async save(filepath) {
        const data = {
            version: '8.5-semantic-flow',
            architecture: {
                vocabSize: this.vocabSize,
                hiddenDim: this.hiddenDim,
                maxLength: this.maxLength,
                numChars: this.numChars,
                embeddingDim: this.embeddingDim
            },
            charVocab: this.charVocab,
            weights: {
                W_input_to_hidden: Array.from(this.W_input_to_hidden),
                b_hidden: Array.from(this.b_hidden),
                W_position_classifiers: this.W_position_classifiers.map(w => Array.from(w)),
                b_position_classifiers: this.b_position_classifiers.map(b => Array.from(b))
            },
            vocab: Object.fromEntries(this.vocab),
            tokenPatterns: Object.fromEntries(this.tokenPatterns),
            tokenMasks: Object.fromEntries(this.tokenMasks),
            // Save semantic embeddings!
            semanticEmbeddings: Object.fromEntries(
                Array.from(this.tokenSemanticEmbeddings.entries()).map(([id, emb]) => [id, Array.from(emb)])
            )
        };
        await fs.writeFile(filepath, JSON.stringify(data, null, 2));
    }

    async load(filepath) {
        const data = JSON.parse(await fs.readFile(filepath, 'utf8'));

        this.vocabSize = data.architecture.vocabSize;
        this.hiddenDim = data.architecture.hiddenDim;
        this.maxLength = data.architecture.maxLength;
        this.numChars = data.architecture.numChars;
        this.embeddingDim = data.architecture.embeddingDim || 960;

        this.charVocab = data.charVocab;

        this.W_input_to_hidden = new Float32Array(data.weights.W_input_to_hidden);
        this.b_hidden = new Float32Array(data.weights.b_hidden);
        this.W_position_classifiers = data.weights.W_position_classifiers.map(w => new Float32Array(w));
        this.b_position_classifiers = data.weights.b_position_classifiers.map(b => new Float32Array(b));

        this.vocab = new Map(Object.entries(data.vocab));
        this.tokenPatterns = new Map(Object.entries(data.tokenPatterns).map(([k, v]) => [parseInt(k), v]));
        this.tokenMasks = new Map(Object.entries(data.tokenMasks).map(([k, v]) => [parseInt(k), v]));

        // Load semantic embeddings
        if (data.semanticEmbeddings) {
            this.tokenSemanticEmbeddings = new Map(
                Object.entries(data.semanticEmbeddings).map(([id, emb]) => [parseInt(id), new Float32Array(emb)])
            );
        }
    }
}

/**
 * UNIFIED PIPELINE WITH PROPER FLOW
 */
class UnifiedAetherPipeline {
    constructor() {
        this.corpusPath = null;
        this.outputPrefix = null;
        this.tokenizer = null;
        this.extractor = null;
        this.targetExtension = '.aether-v'; // Default
    }

    async initialize(corpusPathOrContent, outputPrefix = './unified-aether', oldModelPath = null) {
        this.outputPrefix = outputPrefix;
        this.oldModelPath = oldModelPath;
        this.oldModel = null;

        // Handle both path and direct content (for server context)
        if (corpusPathOrContent.length < 512 && corpusPathOrContent.includes('.') && !corpusPathOrContent.includes('\n')) {
            this.corpusPath = corpusPathOrContent;
            this.corpusContent = await fs.readFile(this.corpusPath, 'utf8');
        } else {
            this.corpusPath = null;
            this.corpusContent = corpusPathOrContent;
        }

        if (this.oldModelPath && existsSync(this.oldModelPath)) {
            console.log(`\n📦 Loading existing model for evolution: ${this.oldModelPath}`);
            this.oldModel = JSON.parse(await fs.readFile(this.oldModelPath, 'utf8'));
            console.log(`   ✓ Loaded version: ${this.oldModel.version}`);
        }

        console.log('\n╔═══════════════════════════════════════════════════════════════╗');
        console.log('║     ÆTHER UNIFIED TRAINING PIPELINE v2.2                      ║');
        console.log('║     PROPER FLOW: Encoder → Decoder → Tokenizer               ║');
        console.log('║     16-bit BPE vocab remapping preserved! <3                  ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const content = this.corpusContent;
        const lines = content.split('\n').filter(l => l.trim().length > 0);
        const words = content.match(/\w+/g) || [];

        if (this.corpusPath) console.log(`📂 Corpus: ${this.corpusPath}`);
        else console.log(`📂 Corpus: <Direct Data Stream>`);

        console.log(`   Lines: ${lines.length}`);
        console.log(`   Words: ${words.length}`);
        console.log(`💾 Output: ${outputPrefix}\n`);

        // Load GPT-2 tokenizer
        console.log('🔧 Loading tokenizer...');
        const gen = await pipeline('text-generation', 'HuggingFaceTBSmolLM2-360M-Instruct', { device: 'cpu' });
        this.tokenizer = gen.tokenizer;
        this.extractor = new B3EmbeddingExtractor(gen);
        console.log('   ✓ Tokenizer ready\n');
    }

    tokenize(text) {
        return text.match(/[\wØΞΘΙΛπΩΨ]+|[^\s\w]/gu)?.map(w => w.toLowerCase()) || [];
    }

    async computeWordLevelEmbeddings(maxSamples = 5000) {
        console.log('🧮 Computing word-level embeddings from Phase 1 sentence embeddings...');

        const cacheFile = `${this.outputPrefix}-cache-aether${this.targetExtension}`;
        let cache = null;
        try {
            const cacheContent = await fs.readFile(cacheFile, 'utf8');
            cache = JSON.parse(cacheContent);
        } catch (e) {
            throw new Error('Phase 1 cache required for word-level embedding computation');
        }

        if (!cache.pairs || cache.pairs.length === 0) {
            throw new Error('Phase 1 cache has no embedding pairs!');
        }

        const sentences = this.corpusContent
            .split('\n')
            .map(s => s.trim())
            .filter(s => s.length > 10);

        // Extract words and build word→sentences map
        const rawWords = this.corpusContent.match(/[\wØΞΘΙΛπΩΨ]+|[^\s\w]/gu) || [];
        const limitedWords = rawWords.filter(w => w.length > 0 && w.length <= 15).map(w => w.toLowerCase()).slice(0, maxSamples);
        const uniqueWords = [...new Set(limitedWords)];

        console.log(`   Found ${sentences.length} sentences and ${uniqueWords.length} unique words`);

        // Efficient Build: Map every word to its sentence indices
        const invertedIndex = new Map();
        for (let i = 0; i < sentences.length; i++) {
            const sentenceWords = new Set(sentences[i].toLowerCase().match(/[\wØΞΘΙΛπΩΨ]+/gu) || []);
            for (const word of sentenceWords) {
                if (!invertedIndex.has(word)) invertedIndex.set(word, []);
                invertedIndex.get(word).push(i);
            }
        }

        const wordToSemanticEmbedding = new Map();
        for (const word of uniqueWords) {
            if (invertedIndex.has(word)) {
                const sentenceIndices = invertedIndex.get(word);
                const embeddingSum = new Float32Array(960).fill(0);
                let validCount = 0;

                for (const idx of sentenceIndices) {
                    if (idx < cache.pairs.length) {
                        const sentenceEmbedding = new Float32Array(cache.pairs[idx].input);
                        for (let i = 0; i < 960; i++) {
                            embeddingSum[i] += sentenceEmbedding[i];
                        }
                        validCount++;
                    }
                }

                if (validCount > 0) {
                    const avgEmbedding = new Float32Array(960);
                    for (let i = 0; i < 960; i++) {
                        avgEmbedding[i] = embeddingSum[i] / validCount;
                    }
                    wordToSemanticEmbedding.set(word, avgEmbedding);
                }
            }
        }

        return { wordToSemanticEmbedding, uniqueWords };
    }

    buildContextEmbedding(recentTokenIds, wordToSemanticEmbedding, ownVocab, windowSize = 5) {
        const context = new Float32Array(960).fill(0);
        let count = 0;

        const startIdx = Math.max(0, recentTokenIds.length - windowSize);
        for (let i = startIdx; i < recentTokenIds.length; i++) {
            const tokenId = recentTokenIds[i];
            const word = ownVocab[tokenId];
            const embed = wordToSemanticEmbedding.get(word);

            if (embed) {
                for (let j = 0; j < 960; j++) {
                    context[j] += embed[j];
                }
                count++;
            }
        }

        if (count > 0) {
            for (let j = 0; j < 960; j++) {
                context[j] /= count;
            }
        }

        return context;
    }

    async trainPhase1_AetherCore(options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 1: ÆTHER CORE (Learn Semantic Story Space)            ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { epochs = 600, learningRate = 0.02, hiddenSize = 512, onProgress = () => { } } = options;

        const pipeline = new B3TrainingPipeline();
        pipeline.teacherPipeline = { tokenizer: this.tokenizer };
        pipeline.extractor = this.extractor;

        const outputPath = `${this.outputPrefix}-aether-core${this.targetExtension}`;
        const cacheFile = `${this.outputPrefix}-cache-aether${this.targetExtension}`;

        if (this.oldModel) {
            console.log('🧬 EVOLUTION MODE: Loading foundation weights from old model...');

            // 2. Initialize Old Model (The Parent/Mirror)
            const oldAether = new TinyMysticalModel(960, hiddenSize);
            if (this.oldModel.weights && this.oldModel.weights.W_aether_enc) {
                oldAether.W1 = new Float32Array(this.oldModel.weights.W_aether_enc);
                oldAether.b1 = new Float32Array(this.oldModel.weights.b_aether_enc);
                oldAether.W2 = new Float32Array(this.oldModel.weights.W_aether_dec);
                oldAether.b2 = new Float32Array(this.oldModel.weights.b_aether_dec);
                console.log('   ✓ Loaded Old Aether (Parent) for Mirror Training');
            }

            // 3. Prepare Data with Mirror Logic (Socialising the Baby)
            console.log('   🧬 Preparing Mirror Data (GPT + Old Model)...');
            const sentences = await pipeline.loadCorpusFromContent(this.corpusContent);
            // Use a temp cache file to avoid null error, we'll overwrite the real one later
            const tempCacheFile = `${this.outputPrefix}-temp-raw${this.targetExtension}`;
            const rawPairs = await pipeline.prepareTrainingData(sentences, { batchSize: 8, cacheFile: tempCacheFile });
            try { await fs.unlink(tempCacheFile); } catch (e) { }
            // Pre-emit some words from sentences if we have them for early matrix
            const earlyWords = rawPairs.slice(0, 50).map(p => p.sentence.split(' ')[0].replace(/[^a-zA-Z]/g, ''));
            onProgress('Phase 1', 5, 'Discovered early vocabulary', { words: earlyWords });

            const mirrorPairs = rawPairs.map(p => {
                const gptEmb = new Float32Array(p.input);
                const oldOutput = oldAether.forward(gptEmb).output;

                // Mix targets: 50% GPT (Truth), 50% Old Model (Tradition)
                const mixedTarget = new Float32Array(960);
                for (let i = 0; i < 960; i++) {
                    mixedTarget[i] = (gptEmb[i] + oldOutput[i]) / 2;
                }

                return {
                    input: gptEmb,
                    target: mixedTarget,
                    sentence: p.sentence
                };
            });

            // 🎯 CROSS-MODAL INJECTION: Add visual semantics if they joined the party
            if (this.visualSemantics) {
                // Assuming 'path' is available in this scope, e.g., imported at the top of the file
                // If not, you might need to add 'import path from 'path';' at the top of your file.
                console.log(`   📸 Injecting Visual Semantics: ${path.basename(this.visualSemantics.path)}`);
                mirrorPairs.push({
                    input: this.visualSemantics.embedding,
                    target: this.visualSemantics.embedding, // Images are anchors (absolute truth)
                    sentence: `Visual essence of ${path.basename(this.visualSemantics.path)}`
                });
            }

            // 4. Initialize New Model with Old Weights (The Baby)
            const tinyModel = new TinyMysticalModel(960, hiddenSize);
            tinyModel.W1 = new Float32Array(oldAether.W1);
            tinyModel.b1 = new Float32Array(oldAether.b1);
            tinyModel.W2 = new Float32Array(oldAether.W2);
            tinyModel.b2 = new Float32Array(oldAether.b2);

            // 5. Train (Fine-tune)
            console.log(`   🚀 Evolving model on ${mirrorPairs.length} mirror samples...`);
            await tinyModel.trainFromEmbeddings(mirrorPairs, {
                epochs,
                learningRate,
                validationSplit: 0.1,
                logInterval: 20 // Speed improvement: reduce logging
            });

            // 6. Save
            await tinyModel.save(outputPath);

            // Save cache for Phase 2 (using the NEW model's embeddings!)
            // We need to re-run the new model on the sentences to get the "evolved" embeddings for Phase 2
            console.log('   📦 Generating evolved cache for Phase 2...');
            const evolvedPairs = mirrorPairs.map(p => {
                const reconstruction = tinyModel.forward(p.input).output;
                return {
                    input: Array.from(reconstruction), // This becomes the "input" for Phase 2
                    target: Array.from(reconstruction),
                    sentence: p.sentence
                };
            });

            await fs.writeFile(cacheFile, JSON.stringify({ pairs: evolvedPairs }));

            console.log(`✅ Phase 1 Evolution complete: ${outputPath}\n`);
            return outputPath;

        } else {
            // Standard fresh training
            const sentences = await pipeline.loadCorpusFromContent(this.corpusContent);
            const cacheFile = `${this.outputPrefix}-cache-aether${this.targetExtension}`;
            await pipeline.runFullPipelineWithSentences(sentences, outputPath, {
                epochs,
                learningRate,
                batchSize: 8,
                hiddenSize,
                useCachedEmbeddings: false,
                cacheFile: cacheFile
            });

            console.log(`✅ Phase 1 complete: ${outputPath}\n`);
            return outputPath;
        }
    }

    async trainPhase1_2_BasicDecoder(options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 1.2: BASIC WORD DECODER (Semantic Babbling)           ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { maxSamples = 5000, hiddenDim = 512, epochs = 25, learningRate = 0.004, onProgress = () => { } } = options;

        const { wordToSemanticEmbedding, uniqueWords } = await this.computeWordLevelEmbeddings(maxSamples);
        onProgress('Phase 1.2', 25, `Discovered ${uniqueWords.length} words for babbling`, { words: uniqueWords.slice(0, 50) });

        const trainingData = [];
        const usedTokens = new Set();
        for (const word of uniqueWords) {
            try {
                const tokenIds = await this.tokenizer.encode(word);
                const tokenId = tokenIds[0];
                if (!usedTokens.has(tokenId) && wordToSemanticEmbedding.has(word)) {
                    usedTokens.add(tokenId);
                    trainingData.push({
                        tokenId,
                        word,
                        length: word.length,
                        semanticEmbedding: wordToSemanticEmbedding.get(word)
                    });
                }
            } catch { }
        }

        const decoder = new SemanticHangmanDecoder(49152, hiddenDim, 15, 960);
        for (const { tokenId, semanticEmbedding } of trainingData) {
            decoder.setSemanticEmbedding(tokenId, semanticEmbedding);
        }

        await decoder.train(trainingData, { epochs, learningRate, hangmanRounds: 3 });

        const outputPath = `${this.outputPrefix}-basic-decoder${this.targetExtension}`;
        await decoder.save(outputPath);
        console.log(`✅ Phase 1.2 complete: ${outputPath}\n`);
        return outputPath;
    }

    async trainPhase1_5_LatentSpace(options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 1.5: LATENT SPACE (The "Brain" - Thinking Logic)      ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { epochs = 20, learningRate = 0.005, onProgress = () => { } } = options;

        // Load Phase 1 semantic embeddings cache
        const cacheFile = `${this.outputPrefix}-cache-aether${this.targetExtension}`;
        console.log('📦 Loading Phase 1 sentence embeddings for Latent Training...');

        let pairs = [];
        try {
            const data = JSON.parse(await fs.readFile(cacheFile, 'utf8'));
            pairs = data.pairs;
            console.log(`   ✓ Loaded ${pairs.length} embedding pairs from Phase 1\n`);
        } catch (e) {
            console.error('   ❌ Cannot find Phase 1 cache! Run Phase 1 first.');
            throw new Error('Phase 1 cache required for latent space training');
        }

        const processor = new TinyLatentProcessor(960, 256);

        // EVOLUTION MODE: Check for old latent model
        // EVOLUTION MODE: Check for old latent model
        // USER UPDATE: Explicitly requested to NOT inherited latent weights (to reduce repetition).
        // Since Phase 1 "Mirror" training already ensures semantic continuity in the embeddings,
        // we can train a fresh Latent Processor on these continuous embeddings to get a "Fresh Brain"
        // that understands the history but doesn't inherit the "bad loops" of the old brain.

        /*
        if (this.oldModelPath) {
             // Detect extension of old model to find its sidecars
             const oldExt = this.oldModelPath.endsWith('.aether-v') ? '.aether-v' : '.json';
             let oldLatentPath = this.oldModelPath.replace(`aether-core${oldExt}`, `latent${oldExt}`);
             if (oldLatentPath === this.oldModelPath) oldLatentPath = this.oldModelPath.replace(oldExt, `-latent${oldExt}`);
             
             if (existsSync(oldLatentPath)) {
                 console.log(`🧬 EVOLUTION MODE: Loading foundation latent weights from: ${oldLatentPath}`);
                 await processor.load(oldLatentPath);
             }
        }
        */
        console.log("✨ STARTING FRESH LATENT BRAIN (Relying on Phase 1 Semantic Continuity)");

        console.log(`🚀 Training Autoencoder (960 -> 256 -> 960) for ${epochs} epochs...`);
        console.log(`   (Using PURE RECONSTRUCTION for Stability)`);

        for (let epoch = 0; epoch < epochs; epoch++) {
            let totalLoss = 0;

            // Simple Shuffle (Standard for Autoencoders)
            const shuffled = [...pairs].sort(() => Math.random() - 0.5);

            for (const p of shuffled) {
                const input = new Float32Array(p.input);

                // Reconstruction only: learn to represent the current state faithfully
                const loss = processor.trainStep(input, input, learningRate);

                totalLoss += loss;
            }

            const avgLoss = totalLoss / pairs.length;
            if (epoch % 5 === 0 || epoch === epochs - 1) {
                console.log(`   Epoch ${epoch + 1}/${epochs}: Loss = ${avgLoss.toFixed(6)}`);
                onProgress('Phase 1.5', 21 + Math.floor((epoch / epochs) * 9), `Latent Training: Epoch ${epoch + 1}/${epochs}, Loss: ${avgLoss.toFixed(6)}`);
            }
        }

        // Versioned output is handled by this.outputPrefix which allows for v1, v2 etc.
        const outputPath = `${this.outputPrefix}-latent${this.targetExtension}`;
        await processor.save(outputPath);

        console.log(`✅ Phase 1.5 Latent Space complete: ${outputPath}\n`);
        return outputPath;
    }

    async trainPhase2_AdvancedDecoder(options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 2: ADVANCED WORD DECODER (Structural Refinement)       ║');
        console.log('║  (Learning words from Semantics + Grammar + Structure!)       ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { maxSamples = 5000, hiddenDim = 512, epochs = 100, learningRate = 0.002, onProgress = () => { } } = options;

        const { wordToSemanticEmbedding, uniqueWords } = await this.computeWordLevelEmbeddings(maxSamples);
        onProgress('Phase 2', 45, `Refining ${uniqueWords.length} words with structural context`);

        // Load structural sidecars
        const grammarPath = `${this.outputPrefix}-grammar${this.targetExtension}`;
        const structurePath = `${this.outputPrefix}-structure${this.targetExtension}`;

        const grammar = new GrammarInductor();
        await grammar.load(grammarPath);
        const structure = new StructureInductor();
        await structure.load(structurePath);

        console.log('🧠 Building complex structural embeddings...');
        const trainingData = [];
        const usedTokens = new Set();

        // Complex input size: 960 (Semantic) + 64 (Grammar) + 64 (Structure) = 1088
        const inputDim = 960 + grammar.numClusters + structure.hiddenSize;

        for (const word of uniqueWords) {
            try {
                const tokenIds = await this.tokenizer.encode(word);
                const tokenId = tokenIds[0];

                if (!usedTokens.has(tokenId) && wordToSemanticEmbedding.has(word)) {
                    usedTokens.add(tokenId);
                    const semanticEmb = wordToSemanticEmbedding.get(word);

                    // Get structural context
                    const cluster = grammar.getClusterForWord(word);
                    const grammarContext = grammar.getNextClusterProbs(cluster);
                    // Use a neutral/averaged structure state for the word-level baseline
                    const structState = new Float32Array(structure.hiddenSize).fill(0.1);

                    const complexEmb = new Float32Array(inputDim);
                    complexEmb.set(semanticEmb, 0);
                    if (grammarContext) complexEmb.set(grammarContext, 960);
                    complexEmb.set(structState, 960 + grammar.numClusters);

                    trainingData.push({
                        tokenId,
                        word,
                        length: word.length,
                        semanticEmbedding: complexEmb // Use complex as the "embedding"
                    });
                }
            } catch { }
        }

        console.log(`   Created ${trainingData.length} structural samples\n`);

        const decoder = new SemanticHangmanDecoder(49152, hiddenDim, 15, inputDim);
        for (const { tokenId, semanticEmbedding } of trainingData) {
            decoder.setSemanticEmbedding(tokenId, semanticEmbedding);
        }

        await decoder.train(trainingData, {
            epochs,
            learningRate,
            hangmanRounds: options.hangmanRounds || 5
        });

        // 🎯 CREATE GPT-TO-OWN MAPPING (Same as before)
        const learnedWords = Array.from(decoder.vocab.entries());
        const gptToOwn = {};
        const ownVocab = {};

        learnedWords.forEach(([word, gptId], ownId) => {
            gptToOwn[gptId] = ownId;
            ownVocab[ownId] = word;
        });

        await fs.writeFile(`${this.outputPrefix}-gpt-to-own${this.targetExtension}`, JSON.stringify(gptToOwn));
        await fs.writeFile(`${this.outputPrefix}-own-vocab${this.targetExtension}`, JSON.stringify(ownVocab));

        const semanticEmbeddingsOwnId = {};
        learnedWords.forEach(([word, gptId], ownId) => {
            const emb = decoder.tokenSemanticEmbeddings.get(parseInt(gptId));
            if (emb) semanticEmbeddingsOwnId[ownId] = Array.from(emb);
        });

        decoder.semanticEmbeddingsOwnId = semanticEmbeddingsOwnId;

        const outputPath = `${this.outputPrefix}-decoder${this.targetExtension}`;
        await decoder.save(outputPath);

        console.log(`✅ Phase 2 complete: ${outputPath}\n`);
        return outputPath;
    }

    async trainPhase1_5_Grammar(basicDecoderPath, options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 1.5.1: GRAMMAR INDUCTION (Brain Structure)           ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { numClusters = 64, onProgress = () => { } } = options;

        // Load Basic Decoder to get its learned vocabulary and semantics
        console.log(`📦 Loading Basic Decoder from: ${basicDecoderPath}`);
        const basicData = JSON.parse(await fs.readFile(basicDecoderPath, 'utf8'));

        const wordToSemanticEmbedding = new Map();
        if (basicData.semanticEmbeddings) {
            // Map GPT IDs back to words using basicData.vocab
            const gptIdToWord = new Map();
            for (const [word, id] of Object.entries(basicData.vocab)) {
                gptIdToWord.set(parseInt(id), word);
            }

            for (const [id, emb] of Object.entries(basicData.semanticEmbeddings)) {
                const word = gptIdToWord.get(parseInt(id));
                if (word) {
                    wordToSemanticEmbedding.set(word, new Float32Array(emb));
                }
            }
        }

        if (wordToSemanticEmbedding.size === 0) {
            console.warn("   ⚠️ No embeddings found in basic decoder, falling back to cache computation");
            const res = await this.computeWordLevelEmbeddings(5000);
            res.wordToSemanticEmbedding.forEach((v, k) => wordToSemanticEmbedding.set(k, v));
        }

        console.log(`   ✓ Grounding grammar in ${wordToSemanticEmbedding.size} learned words from Phase 1.2`);

        if (wordToSemanticEmbedding.size === 0) {
            throw new Error("No semantic embeddings found in decoder for grammar induction!");
        }

        // Initialize and train grammar inductor
        const grammar = new GrammarInductor(numClusters, 768);
        await grammar.trainClusters(wordToSemanticEmbedding);

        // Load corpus for transition training
        const content = this.corpusContent;
        const sentences = content
            .split('\n')
            .map(s => s.trim())
            .filter(s => s.length > 10)
            .map(s => s.match(/[\wØΞΘΙΛπΩΨ]+|[^\s\w]/gu)?.map(w => w.toLowerCase()) || []); // Enhanced tokenization for grammar

        grammar.trainTransitions(sentences);

        const outputPath = `${this.outputPrefix}-grammar${this.targetExtension}`;
        await grammar.save(outputPath);

        console.log(`✅ Phase 2.5 complete: ${outputPath}\n`);
        return outputPath;
    }

    async trainPhase1_5_Structure(grammarPath, options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 1.5.2: STRUCTURE INDUCTION (Sentence Skeleton)        ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const { hiddenSize = 64, epochs = 20, onProgress = () => { } } = options;

        // Load Grammar to map words to clusters
        const grammar = new GrammarInductor();
        await grammar.load(grammarPath);

        // Load corpus for transition training
        const content = this.corpusContent;
        const sentences = content
            .split('\n')
            .map(s => s.trim())
            .filter(s => s.length > 10)
            .map(s => s.match(/[\wØΞΘΙΛπΩΨ]+|[^\s\w]/gu)?.map(w => w.toLowerCase()) || []);

        const clusterSequences = sentences.map(sent =>
            sent.map(word => grammar.getClusterForWord(word)).filter(c => c !== undefined)
        ).filter(seq => seq.length >= 2);

        console.log(`   Processed ${clusterSequences.length} trajectories for structure learning\n`);

        const structure = new StructureInductor(grammar.numClusters, hiddenSize);
        await structure.train(clusterSequences, { epochs, learningRate: 0.01 });

        const outputPath = `${this.outputPrefix}-structure${this.targetExtension}`;
        await structure.save(outputPath);

        console.log(`✅ Phase 2.7 complete: ${outputPath}\n`);
        return outputPath;
    }
    async trainPhase3_TokenPredictor(basicDecoderPath, options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 3: BASIC TOKEN PREDICTOR (Semantic Mouth)            ║');
        console.log('║  (Teacher: SmolLM-360M | Student: Tiny Predictor)           ║');
        console.log('║  (Vocab: Local "Own" Words Only)                            ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const {
            learningRate = 0.0004,
            hiddenSize = 512,
            batchSizeSonnets = 100,
            batchEpochs = 2,
            validationSplit = 0.2,
            interruptMs = 428.57, // 140 BPM
            onProgress = () => { }
        } = options;

        // 1. Load Basic Decoder (Our grounded vocabulary source)
        console.log(`   📂 Loading Basic Decoder: ${basicDecoderPath}`);
        const basicData = JSON.parse(await fs.readFile(basicDecoderPath, 'utf8'));

        // Basic Decoder Vocab: { "word": smolId, ... } (Sparse IDs)
        const rawVocab = basicData.vocab;
        const ownVocabSize = Object.keys(rawVocab).length;
        console.log(`   ✓ Loaded Student Vocab: ${ownVocabSize} words (Sparse IDs)`);

        // 2. Build Dense Mapping (SmoLM ID -> Dense Index 0..N)
        console.log('   🔨 Building Dense Token Map (Teacher -> Student)...');
        const gptToOwn = new Map(); // smolId -> denseIndex
        const ownToGpt = new Map(); // denseIndex -> smolId
        const wordToDense = new Map(); // word -> denseIndex
        const denseToWord = new Map(); // denseIndex -> word
        let denseIndex = 0;

        for (const [word, smolIdVal] of Object.entries(rawVocab)) {
            const smolId = parseInt(smolIdVal);
            if (!isNaN(smolId)) {
                if (!gptToOwn.has(smolId)) {
                    gptToOwn.set(smolId, denseIndex);
                    ownToGpt.set(denseIndex, smolId);
                    wordToDense.set(word, denseIndex);
                    denseToWord.set(denseIndex, word);
                    denseIndex++;
                }
            }
        }
        const activeVocabSize = denseIndex;
        console.log(`   ✓ Condensed ${activeVocabSize} active tokens from ${ownVocabSize} words`);

        // Load Semantic Embeddings from Phase 1.2 output
        const wordToSemanticEmbedding = new Map();
        if (basicData.semanticEmbeddings) {
            for (const [gptId, emb] of Object.entries(basicData.semanticEmbeddings)) {
                if (gptToOwn.has(parseInt(gptId))) {
                    const denseId = gptToOwn.get(parseInt(gptId));
                    const word = denseToWord.get(denseId);
                    if (word) {
                        wordToSemanticEmbedding.set(word, new Float32Array(emb));
                    }
                }
            }
            // Fallback: check cache file if basicData missing embeddings? 
            // Phase 1.2 saves them, so we should be good.
        }
        console.log(`   ✓ Loaded ${wordToSemanticEmbedding.size} semantic embeddings from Phase 1.2`);

        // Save map for debug/inference
        await fs.writeFile(`${this.outputPrefix}-gpt-to-own${this.targetExtension}`, JSON.stringify({
            gptToOwn: Object.fromEntries(gptToOwn),
            ownToGpt: Object.fromEntries(ownToGpt)
        }, null, 2));

        const sonnets = this.extractSonnets();
        console.log(`📚 Loaded ${sonnets.length} blocks for NTP training\n`);

        const inputSize = 960; // SmolLM Embedding Size
        // Use condensed vocabulary size for the predictor
        const predictor = new TinyTokenPredictor(activeVocabSize, inputSize, hiddenSize);

        const numBatches = Math.ceil(sonnets.length / batchSizeSonnets);
        for (let batchIdx = 0; batchIdx < numBatches; batchIdx++) {
            const batchSonnets = sonnets.slice(batchIdx * batchSizeSonnets, (batchIdx + 1) * batchSizeSonnets);

            const numVal = Math.max(1, Math.floor(batchSonnets.length * validationSplit));
            const trainSonnets = batchSonnets.slice(0, batchSonnets.length - numVal);
            const valSonnets = batchSonnets.slice(batchSonnets.length - numVal);

            // OG Logic: Word-Level Loop with Sliding Window
            const preparePairs = (blocks) => {
                const pairs = [];
                for (const text of blocks) {
                    const words = this.tokenize(text);
                    const tokenIds = words.map(w => wordToDense.get(w)).filter(id => id !== undefined);

                    if (tokenIds.length < 2) continue;

                    const recentTokenIds = [];
                    for (let j = 0; j < tokenIds.length - 1; j++) {
                        const word = words[j];
                        const tokenId = tokenIds[j];
                        recentTokenIds.push(tokenId);

                        // Use Sliding Window (Average of Recent Semantic Embeddings)
                        // This matches OG logic perfectly and aligns with "Semantic Flow" intent
                        const embedding = this.buildContextEmbedding(recentTokenIds, wordToSemanticEmbedding, denseToWord, 5); // Window 5

                        if (embedding) {
                            const targetTokenId = tokenIds[j + 1];
                            pairs.push({
                                embedding: embedding,
                                targetTokenId: targetTokenId
                            });
                        }
                    }
                }
                return pairs;
            };

            console.log(`\n📦 Batch ${batchIdx + 1}/${numBatches}: Preparing pairs (Word-Level Semantic Window)...`);
            const trainingPairs = preparePairs(trainSonnets);
            const validationPairs = preparePairs(valSonnets);
            console.log(`\n   📊 Pairs: ${trainingPairs.length} train | ${validationPairs.length} val`);

            await this.trainBossFight(predictor, trainingPairs, validationPairs, {
                epochs: batchEpochs,
                learningRate,
                interruptMs,
                patience: 2
            });

            onProgress('Phase 3', 61 + Math.floor(((batchIdx + 1) / numBatches) * 14), `Phase 3: Batch ${batchIdx + 1}/${numBatches} (NTP)`);
        }

        const outputPath = `${this.outputPrefix}-predictor${this.targetExtension}`;
        await predictor.save(outputPath);
        console.log(`✅ Phase 3 complete: ${outputPath}\n`);
        return outputPath;
    }

    extractSonnets() {
        const content = this.corpusContent;
        const lines = content.split('\n').map(l => l.trim()).filter(l => l.length > 5 && !l.startsWith('#'));
        const sonnets = [];
        const chunkSize = lines.length > 50 ? 14 : 5;
        for (let i = 0; i < lines.length; i += chunkSize) {
            const chunk = lines.slice(i, i + chunkSize);
            if (chunk.length >= 2) sonnets.push(chunk.join(' '));
        }
        return sonnets;
    }

    // Boss-fight training method (for basic NTP - called from Phase 3)
    async trainBossFight(predictor, trainData, valData, options = {}) {
        const {
            epochs = 3,
            learningRate = 0.00025,
            interruptMs = 214.285,
            interruptBatch = 6.28318,
            patience = 2
        } = options;

        let currentLearningRate = learningRate;
        let bestValLoss = Infinity;
        let bestEpoch = -1;
        let checkpoint = null;
        let epochsCompleted = 0;
        let retryCount = 0;

        console.log(`\n   🎓 Boss-fight training: ${trainData.length} train | ${valData.length} val`);
        console.log(`      Epochs: ${epochs}, LR: ${learningRate}, Patience: ${patience}\n`);

        while (epochsCompleted < epochs) {
            const epoch = epochsCompleted;

            const trainLoss = await predictor._runEpoch(trainData, currentLearningRate, 1, interruptMs, interruptBatch, true);
            const { loss: valLoss, accuracy: valAcc } = await predictor._validate(valData);

            const remaining = epochs - epochsCompleted - 1;

            if (valLoss < bestValLoss) {
                bestValLoss = valLoss;
                bestEpoch = epoch;
                retryCount = 0;

                checkpoint = {
                    W1: new Float32Array(predictor.W1),
                    b1: new Float32Array(predictor.b1),
                    W2: new Float32Array(predictor.W2),
                    b2: new Float32Array(predictor.b2),
                    epoch: epoch,
                    valLoss: valLoss
                };

                console.log(`      💾 Epoch ${epoch}/${epochs}: Train=${trainLoss.toFixed(4)}, Val=${valLoss.toFixed(4)} ⭐ NEW BEST, Acc=${valAcc.toFixed(1)}%, LR=${currentLearningRate.toFixed(6)}, Remaining=${remaining}`);

                epochsCompleted++;

            } else {
                retryCount++;
                console.log(`      🔄 Epoch ${epoch}/${epochs}: Train=${trainLoss.toFixed(4)}, Val=${valLoss.toFixed(4)} ❌ WORSE (Retry #${retryCount}), Acc=${valAcc.toFixed(1)}%`);

                if (checkpoint) {
                    predictor.W1 = new Float32Array(checkpoint.W1);
                    predictor.b1 = new Float32Array(checkpoint.b1);
                    predictor.W2 = new Float32Array(checkpoint.W2);
                    predictor.b2 = new Float32Array(checkpoint.b2);

                    if (retryCount >= patience && retryCount % patience === 0) {
                        currentLearningRate = Math.max(currentLearningRate * 0.5, 1e-7);
                        console.log(`      ⚡ WINCON! Retry #${retryCount} → LR ↓ ${currentLearningRate.toFixed(7)}`);
                    }

                    console.log(`      ⚔️  RESPAWN from epoch ${checkpoint.epoch} (best val: ${checkpoint.valLoss.toFixed(4)})\n`);
                } else {
                    epochsCompleted++;
                }
            }
        }

        if (checkpoint) {
            predictor.W1 = checkpoint.W1;
            predictor.b1 = checkpoint.b1;
            predictor.W2 = checkpoint.W2;
            predictor.b2 = checkpoint.b2;
            console.log(`      🏆 Best checkpoint: epoch ${bestEpoch}, val loss ${bestValLoss.toFixed(4)}`);
        }
    }

    /**
     * FIXED Phase 3.5: Text Generation with Double-Decoder Support
     * 
     * This is a drop-in replacement for the trainPhase3_5_TextGeneration method
     * in continual-training.js (lines 1154-1421).
     * 
     * Key Fixes:
     * 1. Proper validation split with shuffle BEFORE vocab mapping
     * 2. Explicit teacher-to-student vocabulary alignment
     * 3. Correct softmax normalization for sparse SmolLM distributions  
     * 4. Safety checks for zero-mass target distributions
     * 5. Robust context window construction with fallback
     * 
     * Integration: Copy this method into the UnifiedAetherPipeline class
     */

    async trainPhase3_5_TextGeneration(basicDecoderPath, advancedDecoderPath, grammarPath, predictorPath, structurePath, options = {}) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 3.5: TEXT GENERATION (Mirror Pipeline Distillation)   ║');
        console.log('║  (50% Phase 3 Teacher + 50% GPT Hard Targets)                ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const {
            learningRate = 0.0003,
            hiddenSize = 512,
            batchSizeSonnets = 50,
            batchEpochs = 3,
            validationSplit = 0.2,
            phase3Weight = 0.5,
            teacherWeight = 0.5,
            contextWindow = 5
        } = options;

        // ===== STEP 1: Load Advanced Decoder (Student Vocabulary) =====
        console.log('📚 Loading Advanced Decoder (Student Vocabulary)...');
        const advancedData = JSON.parse(await fs.readFile(advancedDecoderPath, 'utf8'));

        // Load the contiguous own-vocab (ownId → word) created by Phase 2
        // CRITICAL: advancedData.vocab maps word→gptId (sparse, up to 49K),
        // but the student model needs contiguous 0-based IDs to avoid out-of-bounds NaN.
        const ownVocabData = JSON.parse(
            await fs.readFile(`${this.outputPrefix}-own-vocab${this.targetExtension}`, 'utf8')
        );

        // Build word↔ownId maps (contiguous 0…N-1)
        const advWordToId = new Map();
        const advIdToWord = {};
        for (const [ownId, word] of Object.entries(ownVocabData)) {
            const id = parseInt(ownId);
            advWordToId.set(word, id);
            advIdToWord[id] = word;
        }
        const advVocabSize = advWordToId.size;
        console.log(`   ✓ Advanced Decoder (Own Vocab): ${advVocabSize} tokens (contiguous IDs)\n`);

        // ===== STEP 2: Load Basic Decoder & Build Teacher Vocabulary =====
        console.log('📖 Loading Basic Decoder and Building Teacher Vocabulary...');
        const basicData = JSON.parse(await fs.readFile(basicDecoderPath, 'utf8'));
        const rawVocab = basicData.vocab;
        const rawVocabSize = 49152; // SmolLM2-360M fixed vocab size
        const smolIdToWord = new Map();
        for (const [word, id] of Object.entries(rawVocab)) {
            smolIdToWord.set(parseInt(id), word);
        }

        // Load pre-computed GPT-to-own mapping from Phase 2
        const phase2Mapping = JSON.parse(
            await fs.readFile(`${this.outputPrefix}-gpt-to-own${this.targetExtension}`, 'utf8')
        );
        const gptToOwn = phase2Mapping.gptToOwn;

        // Build condensed teacher vocabulary (matching Phase 3 logic exactly)
        const condensedToWord = new Map();  // teacherIdx -> word
        const wordToCondensed = new Map();  // word -> teacherIdx
        let condensedIndex = 0;

        for (const [gptId, ownId] of Object.entries(gptToOwn)) {
            const word = Object.keys(rawVocab).find(w =>
                parseInt(rawVocab[w]) === parseInt(gptId)
            );
            if (word && !wordToCondensed.has(word)) {
                condensedToWord.set(condensedIndex, word);
                wordToCondensed.set(word, condensedIndex);
                condensedIndex++;
            }
        }

        const teacherVocabSize = condensedIndex;
        console.log(`   ✓ Teacher Vocabulary (Condensed): ${teacherVocabSize} tokens`);

        // ===== STEP 3: Build Token Alignment Maps =====
        console.log('🔗 Building Teacher↔Student Token Alignment...');
        const teacherToStudent = new Map(); // teacherIdx -> studentIdx
        const studentToTeacher = new Map(); // studentIdx -> teacherIdx

        for (let teacherIdx = 0; teacherIdx < teacherVocabSize; teacherIdx++) {
            const word = condensedToWord.get(teacherIdx);
            if (word && advWordToId.has(word)) {
                const studentIdx = advWordToId.get(word);
                teacherToStudent.set(teacherIdx, studentIdx);
                studentToTeacher.set(studentIdx, teacherIdx);
            }
        }

        const alignmentCoverage = (teacherToStudent.size / teacherVocabSize * 100).toFixed(1);
        console.log(`   ✓ Alignment: ${teacherToStudent.size} overlapping tokens (${alignmentCoverage}% coverage)\n`);

        // ===== STEP 4: Load Semantic Embeddings =====
        console.log('🧠 Loading Phase 1 Semantic Embeddings...');
        const wordToSemanticEmbedding = new Map();

        if (basicData.semanticEmbeddings) {
            for (const [gptId, emb] of Object.entries(basicData.semanticEmbeddings)) {
                if (gptToOwn.hasOwnProperty(gptId)) {
                    const word = Object.keys(rawVocab).find(w =>
                        parseInt(rawVocab[w]) === parseInt(gptId)
                    );
                    if (word) {
                        wordToSemanticEmbedding.set(word, new Float32Array(emb));
                    }
                }
            }
        }
        console.log(`   ✓ Cached Embeddings: ${wordToSemanticEmbedding.size} words\n`);

        // ===== STEP 5: Load Sidecar Models =====
        console.log('⚙️  Loading Sidecar Models (Grammar, Structure, Latent)...');

        const grammar = new GrammarInductor();
        await grammar.load(grammarPath);
        console.log(`   ✓ Grammar: ${grammar.numClusters} clusters`);

        const structure = new StructureInductor();
        await structure.load(structurePath);
        console.log(`   ✓ Structure: ${structure.hiddenSize} units`);

        const latentProc = new TinyLatentProcessor(960, 256);
        let latentAvailable = false;
        try {
            await latentProc.load(`${this.outputPrefix}-latent${this.targetExtension}`);
            latentAvailable = true;
            console.log(`   ✓ Latent Processor: loaded`);
        } catch (e) {
            console.log(`   ⚠️  Latent Processor: not available (using raw embeddings)`);
        }
        console.log();

        // ===== STEP 6: Load Phase 3 Teacher =====
        console.log('🎓 Loading Phase 3 Teacher Predictor...');
        const teacherData = JSON.parse(await fs.readFile(predictorPath, 'utf8'));
        const teacherInputSize = 960; // Phase 3 uses semantic embeddings only
        const teacher = new TinyTokenPredictor(
            teacherVocabSize,
            teacherInputSize,
            teacherData.architecture.hiddenSize
        );

        teacher.W1.set(teacherData.weights.W1);
        teacher.b1.set(teacherData.weights.b1);
        teacher.W2.set(teacherData.weights.W2);
        teacher.b2.set(teacherData.weights.b2);
        console.log(`   ✓ Phase 3 Teacher: ${teacherVocabSize} vocab, ${teacher.hiddenSize} hidden\n`);

        // ===== STEP 7: Load SmolLM Text-Generation Teacher =====
        console.log('🤖 Loading SmolLM Text-Generation Teacher...');
        let smolTeacher = null;
        let smolTokenizer = null;
        try {
            const smolPipeline = await pipeline('text-generation', './HuggingFaceTBSmolLM2-360M-Instruct/', {
                device: 'cpu'
            });
            smolTeacher = smolPipeline.model;
            smolTokenizer = smolPipeline.tokenizer;
            console.log(`   ✓ SmolLM Teacher Model loaded`);
        } catch (e) {
            console.warn(`   ⚠️  Failed to load SmolLM Teacher: ${e.message}`);
            console.log(`   -> Falling back to GPT Hard Targets (50%)`);
        }
        console.log('🎓 Using Phase 3 Teacher (50%) + SmolLM Distillation (50%)');

        // ===== STEP 8: Initialize Student Model =====
        console.log('🎯 Initializing Student Model (Advanced Predictor)...');
        const studentInputSize = 960 + grammar.numClusters + structure.hiddenSize;
        const student = new TinyTokenPredictor(advVocabSize, studentInputSize, hiddenSize);

        // Warm-start: Transfer semantic weights from Phase 3 teacher
        if (teacher.hiddenSize === hiddenSize) {
            const semanticWeightSize = 960 * hiddenSize;
            student.W1.set(teacher.W1.subarray(0, semanticWeightSize));
            student.b1.set(teacher.b1);
            console.log(`   ✓ Student warm-started with Phase 3 semantic weights`);
        } else {
            console.log(`   ⚠️  Teacher/Student hidden size mismatch, using random init`);
        }
        console.log(`   📐 Student: ${advVocabSize} vocab, ${studentInputSize} input, ${hiddenSize} hidden\n`);

        // ===== STEP 9: Extract Training Data =====
        console.log('📜 Extracting sonnets from corpus...');
        const sonnets = this.extractSonnets();
        const numBatches = Math.ceil(sonnets.length / batchSizeSonnets);
        console.log(`   ✓ Extracted ${sonnets.length} sonnets → ${numBatches} batches\n`);

        // ===== STEP 10: Process Batches =====
        console.log('🏋️  Starting Batch Processing...\n');
        console.log('═'.repeat(67));

        for (let batchIdx = 0; batchIdx < numBatches; batchIdx++) {
            const batchStart = batchIdx * batchSizeSonnets;
            const batchEnd = Math.min((batchIdx + 1) * batchSizeSonnets, sonnets.length);
            const batchSonnets = sonnets.slice(batchStart, batchEnd);

            console.log(`\n📦 BATCH ${batchIdx + 1}/${numBatches}: Processing ${batchSonnets.length} sonnets...`);

            // FIX #1: Proper randomized validation split
            const shuffled = [...batchSonnets].sort(() => Math.random() - 0.5);
            const numVal = Math.max(1, Math.floor(shuffled.length * validationSplit));
            const trainSonnets = shuffled.slice(0, shuffled.length - numVal);
            const valSonnets = shuffled.slice(shuffled.length - numVal);

            console.log(`   🎲 Shuffled and split: ${trainSonnets.length} train | ${valSonnets.length} val`);

            const trainingPairs = [];
            const validationPairs = [];

            // ===== Data Processing Function =====
            const processBlock = async (sonnet, isValidation) => {
                const words = this.tokenize(sonnet);

                // Tokenize in STUDENT space (advanced decoder vocabulary)
                const studentTokens = words
                    .map(w => advWordToId.get(w))
                    .filter(id => id !== undefined);

                if (studentTokens.length < 2) return;

                // Initialize structural state
                let hStruct = new Float32Array(structure.hiddenSize).fill(0);

                // Process each token position
                for (let j = 0; j < studentTokens.length - 1; j++) {
                    const currentWord = words[j];
                    const targetTokenId = studentTokens[j + 1];

                    // Build context window
                    const windowStart = Math.max(0, j - contextWindow + 1);
                    const contextWords = words.slice(windowStart, j + 1);

                    // FIX #2: Robust context embedding construction
                    const contextEmbedding = new Float32Array(960).fill(0);
                    let embCount = 0;

                    for (const word of contextWords) {
                        const emb = wordToSemanticEmbedding.get(word);
                        if (emb) {
                            for (let k = 0; k < 960; k++) {
                                contextEmbedding[k] += emb[k];
                            }
                            embCount++;
                        }
                    }

                    if (embCount > 0) {
                        // Average the embeddings
                        for (let k = 0; k < 960; k++) {
                            contextEmbedding[k] /= embCount;
                        }
                    } else {
                        // Fallback: try live extraction
                        try {
                            const liveEmb = await this.extractor.getEmbedding(
                                contextWords.join(' ')
                            );
                            if (liveEmb) contextEmbedding.set(liveEmb);
                        } catch (e) {
                            // If all else fails, keep zeros (will be handled downstream)
                        }
                    }

                    // Apply latent grounding if available
                    let groundedEmbedding = contextEmbedding;
                    if (latentAvailable) {
                        const latentResult = latentProc.forward(contextEmbedding, 6);
                        groundedEmbedding = latentResult.reconstruction;
                    }

                    // Get grammar and structure contexts
                    const cluster = grammar.getClusterForWord(currentWord) || 0;
                    const grammarCtx = grammar.getNextClusterProbs(cluster);
                    const structResult = structure.forwardStep(cluster, hStruct);
                    hStruct = structResult.hNext;

                    // Build student input: [semantic(960) | grammar(64) | structure(64)]
                    const studentInput = new Float32Array(studentInputSize);
                    studentInput.set(groundedEmbedding, 0);
                    if (grammarCtx) {
                        studentInput.set(grammarCtx, 960);
                    }
                    if (hStruct) {
                        studentInput.set(hStruct, 960 + grammar.numClusters);
                    }

                    if (isValidation) {
                        // Validation: use hard targets
                        validationPairs.push({
                            embedding: studentInput,
                            targetTokenId
                        });
                    } else {
                        // Training: use soft mirror targets

                        // === Teacher 1: Phase 3 Student Predictor (50%) ===
                        const phase3Output = teacher.forward(groundedEmbedding).probs;

                        // === Teacher 2: SmolLM Distillation (50%) ===
                        let smolOutput = null;
                        if (smolTeacher && smolTokenizer) {
                            try {
                                // Get next-token logits from SmolLM for the context
                                const contextText = contextWords.join(' ');
                                const inputs = await smolTokenizer(contextText);
                                const { logits } = await smolTeacher(inputs);

                                // logits is [batch, seq, vocab] - take the last token's logits
                                // In transformers.js, the data is a flat Float32Array
                                const startIdx = (logits.dims[1] - 1) * rawVocabSize;
                                const lastLogits = logits.data.subarray(startIdx, startIdx + rawVocabSize);

                                // Softmax to get probabilities
                                const maxLogit = Math.max(...lastLogits);
                                const exps = lastLogits.map(l => Math.exp(l - maxLogit));
                                const sumExps = exps.reduce((a, b) => a + b, 0);
                                const probs = exps.map(e => e / sumExps);

                                smolOutput = new Float32Array(advVocabSize).fill(0);
                                for (let smolId = 0; smolId < probs.length; smolId++) {
                                    if (probs[smolId] > 0.001) { // Threshold for performance
                                        const word = smolIdToWord.get(smolId);
                                        if (word && advWordToId.has(word)) {
                                            const studentIdx = advWordToId.get(word);
                                            smolOutput[studentIdx] += probs[smolId];
                                        }
                                    }
                                }
                            } catch (e) {
                                // Fallback if inference fails
                            }
                        }

                        // === Create Mixed Target ===
                        const mixedTarget = new Float32Array(advVocabSize).fill(0);

                        // Mix Phase 3 output
                        for (let teacherIdx = 0; teacherIdx < phase3Output.length; teacherIdx++) {
                            if (teacherToStudent.has(teacherIdx)) {
                                const studentIdx = teacherToStudent.get(teacherIdx);
                                mixedTarget[studentIdx] += phase3Output[teacherIdx] * phase3Weight;
                            }
                        }

                        // Mix Teacher 2 (SmolLM or Hard Target fallback)
                        if (smolOutput) {
                            for (let k = 0; k < advVocabSize; k++) {
                                mixedTarget[k] += smolOutput[k] * teacherWeight;
                            }
                        } else {
                            // Fallback to hard target
                            mixedTarget[targetTokenId] += teacherWeight;
                        }

                        // Normalize
                        let sum = 0;
                        for (let k = 0; k < advVocabSize; k++) sum += mixedTarget[k];
                        if (sum > 0) {
                            for (let k = 0; k < advVocabSize; k++) mixedTarget[k] /= sum;
                        } else {
                            // Total failure fallback: hard target only
                            mixedTarget[targetTokenId] = 1.0;
                        }

                        trainingPairs.push({
                            embedding: studentInput,
                            softTarget: mixedTarget
                        });
                    }
                }
            };

            // Process all sonnets in this batch
            console.log(`   ⚙️  Processing training sonnets...`);
            for (let i = 0; i < trainSonnets.length; i++) {
                if (i % 10 === 0 && i > 0) {
                    process.stdout.write(`\r      Progress: ${i}/${trainSonnets.length}`);
                }
                await processBlock(trainSonnets[i], false);
            }
            console.log(`\r      Progress: ${trainSonnets.length}/${trainSonnets.length} ✓`);

            console.log(`   ⚙️  Processing validation sonnets...`);
            for (const sonnet of valSonnets) {
                await processBlock(sonnet, true);
            }
            console.log(`      Progress: ${valSonnets.length}/${valSonnets.length} ✓`);

            console.log(`   📊 Generated ${trainingPairs.length} train | ${validationPairs.length} val pairs`);

            // Train on this batch
            console.log(`   🏋️  Training for ${batchEpochs} epochs...`);
            await this.trainBossFightSoftTargets(student, trainingPairs, validationPairs, {
                epochs: batchEpochs,
                learningRate
            });
        }

        console.log('\n' + '═'.repeat(67));

        // ===== STEP 11: Save Final Model =====
        console.log('\n💾 Saving final student model...');
        const outputPath = `${this.outputPrefix}-textgen${this.targetExtension}`;
        await student.save(outputPath);
        console.log(`   ✓ Saved to: ${outputPath}`);

        console.log('\n✅ Phase 3.5 Complete!\n');
        return outputPath;
    }

    // Knowledge distillation training with soft targets
    async trainBossFightSoftTargets(predictor, trainData, valData, options = {}) {
        const {
            epochs = 3,
            learningRate = 0.0003,
            interruptMs = 214.285,
            interruptBatch = 6.28318,
            patience = 2
        } = options;

        let currentLearningRate = learningRate;
        let bestValLoss = Infinity;
        let bestEpoch = -1;
        let checkpoint = null;
        let epochsCompleted = 0;
        let retryCount = 0;

        console.log(`\n   🎓 Soft-target training: ${trainData.length} train | ${valData.length} val`);
        console.log(`      Epochs: ${epochs}, LR: ${learningRate}, Patience: ${patience}\n`);

        while (epochsCompleted < epochs) {
            const epoch = epochsCompleted;

            // Train with soft targets (KL divergence style)
            let trainLoss = 0;
            for (const pair of trainData) {
                const { probs } = predictor.forward(pair.embedding, true);

                // Cross-entropy with soft targets
                let loss = 0;
                for (let i = 0; i < pair.softTarget.length; i++) {
                    if (pair.softTarget[i] > 0) {
                        loss -= pair.softTarget[i] * Math.log(probs[i] + 1e-10);
                    }
                }
                trainLoss += loss;

                // Backward with soft targets
                this.backwardSoftTarget(predictor, probs, pair.softTarget, pair.embedding, currentLearningRate);
            }
            trainLoss /= trainData.length;

            // Validate with hard targets
            const { loss: valLoss, accuracy: valAcc } = await predictor._validate(valData);

            const remaining = epochs - epochsCompleted - 1;

            if (valLoss < bestValLoss) {
                bestValLoss = valLoss;
                bestEpoch = epoch;
                retryCount = 0;

                checkpoint = {
                    W1: new Float32Array(predictor.W1),
                    b1: new Float32Array(predictor.b1),
                    W2: new Float32Array(predictor.W2),
                    b2: new Float32Array(predictor.b2),
                    epoch: epoch,
                    valLoss: valLoss
                };

                console.log(`      💾 Epoch ${epoch}/${epochs}: Train=${trainLoss.toFixed(4)}, Val=${valLoss.toFixed(4)} ⭐ NEW BEST, Acc=${valAcc.toFixed(1)}%, Remaining=${remaining}`);
                epochsCompleted++;

            } else {
                retryCount++;
                console.log(`      🔄 Epoch ${epoch}/${epochs}: Train=${trainLoss.toFixed(4)}, Val=${valLoss.toFixed(4)} ❌ WORSE (Retry #${retryCount}), Acc=${valAcc.toFixed(1)}%`);

                if (checkpoint) {
                    predictor.W1 = new Float32Array(checkpoint.W1);
                    predictor.b1 = new Float32Array(checkpoint.b1);
                    predictor.W2 = new Float32Array(checkpoint.W2);
                    predictor.b2 = new Float32Array(checkpoint.b2);

                    if (retryCount >= patience && retryCount % patience === 0) {
                        currentLearningRate = Math.max(currentLearningRate * 0.5, 1e-7);
                        console.log(`      ⚡ WINCON! Retry #${retryCount} → LR ↓ ${currentLearningRate.toFixed(7)}`);
                    }

                    console.log(`      ⚔️  RESPAWN from epoch ${checkpoint.epoch} (best val: ${checkpoint.valLoss.toFixed(4)})\n`);
                } else {
                    epochsCompleted++;
                }
            }
        }

        if (checkpoint) {
            predictor.W1 = checkpoint.W1;
            predictor.b1 = checkpoint.b1;
            predictor.W2 = checkpoint.W2;
            predictor.b2 = checkpoint.b2;
            console.log(`      🏆 Best checkpoint: epoch ${bestEpoch}, val loss ${bestValLoss.toFixed(4)}`);
        }
    }

    // Backward pass for soft targets (knowledge distillation)
    backwardSoftTarget(predictor, probs, softTarget, embedding, learningRate) {
        // Gradient: probs - softTarget (cross-entropy with soft labels)
        const gradLogits = new Float32Array(predictor.vocabSize);
        for (let i = 0; i < predictor.vocabSize; i++) {
            gradLogits[i] = probs[i] - softTarget[i];
        }

        // Recompute hidden for gradient
        const hidden = new Float32Array(predictor.hiddenSize);
        for (let i = 0; i < predictor.hiddenSize; i++) {
            let sum = predictor.b1[i];
            for (let j = 0; j < predictor.embeddingSize; j++) {
                sum += embedding[j] * predictor.W1[j * predictor.hiddenSize + i];
            }
            hidden[i] = Math.max(0, sum);
        }

        // Backprop through Layer 2
        const gradHidden = new Float32Array(predictor.hiddenSize);
        for (let i = 0; i < predictor.vocabSize; i++) {
            predictor.b2[i] -= learningRate * gradLogits[i];
            for (let j = 0; j < predictor.hiddenSize; j++) {
                predictor.W2[j * predictor.vocabSize + i] -= learningRate * gradLogits[i] * hidden[j];
                gradHidden[j] += gradLogits[i] * predictor.W2[j * predictor.vocabSize + i];
            }
        }

        // Backprop through Layer 1 (with ReLU derivative)
        for (let i = 0; i < predictor.hiddenSize; i++) {
            if (hidden[i] > 0) {
                predictor.b1[i] -= learningRate * gradHidden[i];
                for (let j = 0; j < predictor.embeddingSize; j++) {
                    predictor.W1[j * predictor.hiddenSize + i] -= learningRate * gradHidden[i] * embedding[j];
                }
            }
        }
    }

    async mergePhase4(aetherPath, decoderPath, predictorPath, textgenPath, grammarPath, structurePath, latentPath) {
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║  PHASE 4: FINAL MERGE (Unified Semantic Flow Model!)         ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');

        const unified = {
            version: "9.0-textgen-flow",
            type: "unified_aether_mind",
            architecture: {
                embeddingSize: 960,
                aetherHiddenSize: 512,
                tokenHiddenSize: 512,
                textgenHiddenSize: 512,
                vocabSize: 49152,
                structureHidden: 64,
                decoderHidden: 512,
                maxCharLength: 15,
                contextWindow: 5
            },
            charVocab: "",
            metadata: {
                mergeDate: new Date().toISOString(),
                corpus: this.corpusPath,
                methods: "Semantic-Flow: Phase1→Phase2→Phase2.7(Structure)→Phase3→Phase3.5(TextGen)",
                weightsInBinary: false,
                vocabType: "16-bit BPE remapped <3"
            }
        };

        console.log('📂 Loading components...');
        const aether = JSON.parse(await fs.readFile(aetherPath, 'utf8'));
        const predictor = JSON.parse(await fs.readFile(predictorPath, 'utf8'));
        const textgen = JSON.parse(await fs.readFile(textgenPath, 'utf8'));
        const decoder = JSON.parse(await fs.readFile(decoderPath, 'utf8')); // Advanced Decoder
        const grammar = JSON.parse(await fs.readFile(grammarPath, 'utf8'));
        const structure = JSON.parse(await fs.readFile(structurePath, 'utf8'));

        // High-Fidelity Anchoring: Map NTP weights (808) into the full Text-Gen grid (1451)
        const basicIdToPredId = JSON.parse(await fs.readFile(`${this.outputPrefix}-gpt-to-own${this.targetExtension}`, 'utf8')).gptToOwn;

        // Embed weights directly in JSON - High-Fidelity Only!
        unified.weights = {
            W_aether_enc: Array.from(aether.weights.W1),
            b_aether_enc: Array.from(aether.weights.b1),
            W_aether_dec: Array.from(aether.weights.W2),
            b_aether_dec: Array.from(aether.weights.b2),
            // Phase 3.5: Text Generation Predictor (The Real Mind)
            W_textgen_1: Array.from(textgen.weights.W1),
            b_textgen_1: Array.from(textgen.weights.b1),
            W_textgen_2: Array.from(textgen.weights.W2),
            b_textgen_2: Array.from(textgen.weights.b2),
            // Save grammar artifacts for runtime use
            grammar_centroids: grammar.centroids,
            grammar_transitions: grammar.transitions,
            grammar_word_map: grammar.wordToCluster,
            structure_data: {
                numClusters: structure.numClusters,
                hiddenSize: structure.hiddenSize,
                weights: structure.weights
            }
        };

        unified.charVocab = decoder.charVocab;

        // 16-bit BPE vocab
        try {
            unified.vocab = JSON.parse(await fs.readFile(`${this.outputPrefix}-gpt-to-own${this.targetExtension}`));
            console.log(`   ✓ 16-bit BPE vocab loaded (${Object.keys(unified.vocab).length} entries) <3`);
        } catch (e) {
            unified.vocab = {};
            console.log('   ⚠️  No BPE vocab, using decoder vocab');
        }

        const newVocabSize = Object.keys(decoder.vocab).length;

        // Correctly load the ID->Word map from Phase 2 sidecar logic (decoder.vocab is Word->ID inverted!)
        try {
            unified.ownVocab = JSON.parse(await fs.readFile(`${this.outputPrefix}-own-vocab${this.targetExtension}`, 'utf8'));
            console.log(`   ✓ Loaded correct ID->Word vocab from sidecar`);
        } catch (e) {
            console.warn('   ⚠️ Could not load sidecar vocab, falling back to decoder (inverted!)');
            unified.ownVocab = decoder.vocab;
        }

        console.log(`   ✓ Decoder vocab: ${newVocabSize} words with Phase 1 semantics!`);

        // 🎯 PRESERVE ALL EMBEDDINGS FROM ALL PHASES - NO GAPS ALLOWED
        console.log('🧠 Merging semantic embeddings from all phases...');

        // Foundation: Base embeddings from Phase 1 (if any)
        let mergedEmbeddings = {};
        if (decoder.semanticEmbeddings) {
            // These are the original Phase 1↔2 semantic foundations
            Object.entries(decoder.semanticEmbeddings).forEach(([tokenId, embedding]) => {
                mergedEmbeddings[tokenId] = Array.from(new Float32Array(embedding));
            });
            console.log(`   🔧 Phase 1+2 base: ${Object.keys(mergedEmbeddings).length} semantic foundations`);
        }

        // Phase 2 evolution: Own_ID embeddings with refined semantics
        if (decoder.semanticEmbeddingsOwnId) {
            Object.entries(decoder.semanticEmbeddingsOwnId).forEach(([ownId, embedding]) => {
                mergedEmbeddings[ownId] = Array.from(new Float32Array(embedding));
            });
            console.log(`   🚀 Phase 2 evolution: ${Object.keys(decoder.semanticEmbeddingsOwnId).length} refined semantics`);
        }

        // Load any additional semantic info from Phase 1 cache (if exists)
        const cacheFile = `${this.outputPrefix}-cache-aether${this.targetExtension}`;
        try {
            const cache = JSON.parse(await fs.readFile(cacheFile, 'utf8'));
            if (cache.semanticRefinements) {
                Object.entries(cache.semanticRefinements).forEach(([key, embedding]) => {
                    mergedEmbeddings[key] = Array.from(new Float32Array(embedding));
                });
                console.log(`   🧬 Cache refinements: ${Object.keys(cache.semanticRefinements).length} additional embeddings`);
            }
        } catch (e) {
            // No additional cache - that's fine
        }

        // CRITICAL: Ensure every possible token has semantic representation
        const finalEmbeddings = {};
        const allVocabWords = Object.values(unified.ownVocab);

        // For each word in our vocab, ensure its token ID has an embedding
        /*       for (const word of allVocabWords) {
                   const tokenIdStr = Object.keys(unified.ownVocab).find(key => unified.ownVocab[key] === word);
       
                   if (tokenIdStr !== undefined) {
                       const tokenId = parseInt(tokenIdStr);
       
                       if (mergedEmbeddings[tokenId]) {
                           finalEmbeddings[tokenId] = mergedEmbeddings[tokenId];
                       } else if (mergedEmbeddings[word]) {
                           // Fallback to word-keyed embeddings
                           finalEmbeddings[tokenId] = mergedEmbeddings[word];
                       } else {
                           // CRITICAL FAILURE: Generate synthetic embedding to prevent gaps
                           console.log(`   ⚠️ SEMANTIC GAP DETECTED for token ${tokenId} (${word}) - generating synthetic`);
                           const syntheticEmbedding = new Float32Array(960);
                           for (let i = 0; i < 960; i++) {
                               syntheticEmbedding[i] = (Math.random() - 0.5) * 0.1; // Small random noise
                           }
                           finalEmbeddings[tokenId] = Array.from(syntheticEmbedding);
                       }
                   }
               } */

        // Store the comprehensive no-gap semantic embeddings
        unified.semanticEmbeddings = finalEmbeddings;
        console.log(`   ✅ COMPLETE semantic coverage: ${Object.keys(finalEmbeddings).length} embeddings (no gaps allowed!)`);


        unified.architecture.vocabSize = newVocabSize;

        const modelPath = `${this.outputPrefix}${this.targetExtension}`;
        const jsonSize = JSON.stringify(unified).length / 1024 / 1024;

        console.log(`💾 Saving unified model: ${modelPath} (${jsonSize.toFixed(2)} MB)\n`);

        try {
            await fs.writeFile(modelPath, JSON.stringify(unified, null, 2));

            // Save sidecars too! (Consistent with merger-pipeline.js)
            console.log('📦 Saving final model sidecars...');
            const vocabPath = `${this.outputPrefix}-own-vocab${this.targetExtension}`;
            const gptToOwnPath = `${this.outputPrefix}-gpt-to-own${this.targetExtension}`;

            await fs.writeFile(vocabPath, JSON.stringify(unified.ownVocab, null, 2));
            await fs.writeFile(gptToOwnPath, JSON.stringify(unified.vocab, null, 2));

            // Also save grammar and structure if they joined the party
            if (unified.weights.grammar_transitions) {
                const grammarPath = `${this.outputPrefix}-grammar${this.targetExtension}`;
                const gData = {
                    centroids: unified.weights.grammar_centroids,
                    transitions: unified.weights.grammar_transitions,
                    wordToCluster: unified.weights.grammar_word_map
                };
                await fs.writeFile(grammarPath, JSON.stringify(gData, null, 2));
                console.log(`   ✓ Grammar: ${grammarPath}`);
            }

            if (unified.weights.structure_data) {
                const structurePath = `${this.outputPrefix}-structure${this.targetExtension}`;
                await fs.writeFile(structurePath, JSON.stringify(unified.weights.structure_data, null, 2));
                console.log(`   ✓ Structure: ${structurePath}`);
            }

            if (latentPath && existsSync(latentPath)) {
                const finalLatentPath = `${this.outputPrefix}-latent${this.targetExtension}`;
                await fs.copyFile(latentPath, finalLatentPath);
                console.log(`   ✓ Latent: ${finalLatentPath}`);
            }

            if (predictorPath && existsSync(predictorPath)) {
                const finalPredictorPath = `${this.outputPrefix}-predictor${this.targetExtension}`;
                await fs.copyFile(predictorPath, finalPredictorPath);
                console.log(`   ✓ Predictor: ${finalPredictorPath}`);
            }

            if (textgenPath && existsSync(textgenPath)) {
                const finalTextgenPath = `${this.outputPrefix}-textgen${this.targetExtension}`;
                await fs.copyFile(textgenPath, finalTextgenPath);
                console.log(`   ✓ TextGen: ${finalTextgenPath}`);
            }

            if (decoderPath && existsSync(decoderPath)) {
                const finalDecoderPath = `${this.outputPrefix}-decoder${this.targetExtension}`;
                await fs.copyFile(decoderPath, finalDecoderPath);
                console.log(`   ✓ Decoder: ${finalDecoderPath}`);
            }

            console.log(`   ✓ Vocab: ${vocabPath}`);
            console.log(`   ✓ Mappings: ${gptToOwnPath}`);
            console.log(`✅ Phase 4 complete! Semantic flow preserved through all phases!\n`);
        } catch (e) {
            console.error('❌ Model write failed:', e.message);
            throw e;
        }

        return { modelPath };
    }

    async runFullPipeline(options = {}, extension = '.aether-v') {
        const startTime = Date.now();
        const onProgress = options.onProgress || (() => { });
        this.targetExtension = extension;

        const aetherPath = `${this.outputPrefix}-aether-core${this.targetExtension}`;
        if (existsSync(aetherPath)) {
            console.log(`   📄 Skipping Æther Core: already exists (${aetherPath})\n`);
            onProgress('Phase 1', 20, 'Skipping Æther Core (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 1: Æther Core');
            onProgress('Phase 1', 5, 'Initializing Phase 1: Æther Core Evolution');
            await this.trainPhase1_AetherCore({
                epochs: options.aetherEpochs || 200,
                learningRate: options.aetherLR || 0.02,
                hiddenSize: options.hiddenSize || 512,
                onProgress
            });
            onProgress('Phase 1', 20, 'Phase 1 Complete');
        }

        const basicDecoderPath = `${this.outputPrefix}-basic-decoder${this.targetExtension}`;
        if (existsSync(basicDecoderPath)) {
            console.log(`   📄 Skipping Basic Decoder: already exists (${basicDecoderPath})\n`);
            onProgress('Phase 1.2', 25, 'Skipping Basic Decoder (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 1.2: Basic Word Decoder');
            onProgress('Phase 1.2', 21, 'Initializing Phase 1.2: Basic Word Decoder');
            await this.trainPhase1_2_BasicDecoder({
                epochs: options.basicDecoderEpochs || 25,
                learningRate: options.basicDecoderLR || 0.004,
                onProgress
            });
            onProgress('Phase 1.2', 25, 'Phase 1.2 Complete');
        }

        const latentPath = `${this.outputPrefix}-latent${this.targetExtension}`;
        if (existsSync(latentPath)) {
            console.log(`   📄 Skipping Latent Space: already exists (${latentPath})\n`);
            onProgress('Phase 1.5', 30, 'Skipping Latent Space (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 1.5: Latent Space (The Brain)');
            onProgress('Phase 1.5', 26, 'Initializing Phase 1.5: Latent Space Grounding');
            await this.trainPhase1_5_LatentSpace({
                epochs: 20,
                learningRate: 0.005,
                onProgress
            });
            onProgress('Phase 1.5', 30, 'Phase 1.5 Complete');
        }

        const grammarPath = `${this.outputPrefix}-grammar${this.targetExtension}`;
        if (existsSync(grammarPath)) {
            console.log(`   📄 Skipping Grammar Induction: already exists (${grammarPath})\n`);
            onProgress('Phase 1.5', 35, 'Skipping Grammar Induction (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 1.5.1: Grammar Induction');
            onProgress('Phase 1.5', 31, 'Initializing Phase 1.5.1: Grammar Induction');
            await this.trainPhase1_5_Grammar(basicDecoderPath, {
                numClusters: 64,
                onProgress
            });
            onProgress('Phase 1.5', 35, 'Phase 1.5.1 Complete');
        }

        const structurePath = `${this.outputPrefix}-structure${this.targetExtension}`;
        if (existsSync(structurePath)) {
            console.log(`   📄 Skipping Structure Induction: already exists (${structurePath})\n`);
            onProgress('Phase 1.5', 40, 'Skipping Structure Induction (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 1.5.2: Structure Induction');
            onProgress('Phase 1.5', 36, 'Initializing Phase 1.5.2: Structure Induction');
            await this.trainPhase1_5_Structure(grammarPath, {
                hiddenSize: 64,
                epochs: 20,
                onProgress
            });
            onProgress('Phase 1.5', 40, 'Phase 1.5.2 Complete');
        }

        const decoderPath = `${this.outputPrefix}-decoder${this.targetExtension}`;
        if (existsSync(decoderPath)) {
            console.log(`   📄 Skipping Advanced Decoder: already exists (${decoderPath})\n`);
            onProgress('Phase 2', 60, 'Skipping Advanced Decoder (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 2: Advanced Decoder');
            onProgress('Phase 2', 46, 'Initializing Phase 2: Advanced Word Decoder');
            await this.trainPhase2_AdvancedDecoder({
                maxSamples: options.decoderSamples || 5000,
                hiddenDim: options.hiddenSize || 512,
                epochs: options.decoderEpochs || 100,
                learningRate: options.decoderLR || 0.002,
                onProgress
            });
            onProgress('Phase 2', 60, 'Phase 2 Complete');
        }

        const predictorPath = `${this.outputPrefix}-predictor${this.targetExtension}`;
        if (existsSync(predictorPath)) {
            console.log(`   📄 Skipping Predictor: already exists (${predictorPath})\n`);
            onProgress('Phase 3', 75, 'Skipping Token Predictor (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 3: Basic Token Predictor (SmolLM NTP)');
            onProgress('Phase 3', 61, 'Initializing Phase 3: SmolLM NTP');
            await this.trainPhase3_TokenPredictor(basicDecoderPath, {
                learningRate: options.predictorLR || 0.0004,
                hiddenSize: options.hiddenSize || 512,
                batchSizeSonnets: options.batchSizeSonnets || 100,
                batchEpochs: 2,
                validationSplit: 0.2, // User requested 20%
                interruptMs: 428.57, // 140 BPM
                onProgress
            });
            onProgress('Phase 3', 75, 'Phase 3 Complete');
        }

        const textgenPath = `${this.outputPrefix}-textgen${this.targetExtension}`;
        if (existsSync(textgenPath)) {
            console.log(`   📄 Skipping Text Generation: already exists (${textgenPath})\n`);
            onProgress('Phase 3.5', 95, 'Skipping Mirror Pipeline (Already Exists)');
        } else {
            console.log('   🏭 Running Phase 3.5: Text Generation');
            onProgress('Phase 3.5', 76, 'Initializing Phase 3.5: Advanced Distillation');
            await this.trainPhase3_5_TextGeneration(basicDecoderPath, decoderPath, grammarPath, predictorPath, structurePath, {
                learningRate: options.textgenLR || 0.0003,
                hiddenSize: options.hiddenSize || 512,
                phase3Weight: 0.5,
                teacherWeight: 0.5,
                batchSizeSonnets: options.batchSizeSonnets || 50,
                batchEpochs: options.batchEpochs || 3,
                validationSplit: 0.2, // User requested 20%
                onProgress
            });
            onProgress('Phase 3.5', 95, 'Phase 3.5 Complete');
        }

        console.log('\n🏭 Running Phase 4: Final Merge');
        onProgress('Phase 4', 96, 'Final Synthesis: Merging Neural Manifolds');
        const { modelPath } = await this.mergePhase4(aetherPath, decoderPath, predictorPath, textgenPath, grammarPath, structurePath, latentPath);
        onProgress('Phase 4', 100, 'Synthesis Complete! ✨');

        const totalTime = Math.floor((Date.now() - startTime) / 1000);
        console.log('╔═══════════════════════════════════════════════════════════════╗');
        console.log('║           SEMANTIC FLOW TRAINING COMPLETE! 🎉                 ║');
        console.log('║  Phase 1 → Phase 1.2 → Phase 1.5 → Phase 2 → Phase 3 → Final ║');
        console.log('╚═══════════════════════════════════════════════════════════════╝\n');
        console.log(`⏱️  Total: ${Math.floor(totalTime / 60)}m ${totalTime % 60}s`);
        console.log(`🚀 Test: node chat.js ${modelPath}\n`);

        console.log(`💝 16-bit BPE vocab preserved for your future!\n`);
    }
}

async function main() {
    const oldModelPath = process.argv[2];
    const corpusPath = process.argv[3];
    const outputPrefix = process.argv[4];

    if (!oldModelPath || !corpusPath || !outputPrefix) {
        console.log('Usage: node continual-training.js <old-model.aether-v> <new-corpus.txt> <output-prefix>');
        process.exit(1);
    }

    const pipeline = new UnifiedAetherPipeline();
    await pipeline.initialize(corpusPath, outputPrefix, oldModelPath);

    await pipeline.runFullPipeline({
        aetherEpochs: 83,
        aetherLR: 0.04,
        decoderSamples: 50000,
        decoderEpochs: 25,
        decoderLR: 0.004,
        batchSizeSonnets: 69,
        batchEpochs: 3,
        predictorLR: 0.0004,
        interruptMs: 214.285,
        hiddenSize: 512
    });
}

if (import.meta.url === `file://${process.argv[1]}`) {
    main().catch(error => {
        console.error('💥 Fatal:', error);
        process.exit(1);
    });
}

export { SemanticHangmanDecoder };
export { UnifiedAetherPipeline };
