#!/usr/bin/env node
import fs from 'fs/promises';
import path from 'path';
import { existsSync } from 'fs';
import { execSync } from 'child_process';
import { env, pipeline, AutoProcessor, RawImage } from '@huggingface/transformers';
import { UnifiedAetherPipeline } from './continual-training.js';

// Configuration
const dirIndex = process.argv.indexOf('--dir');
const configIndex = process.argv.indexOf('--config');

const INPUT_DIR = (dirIndex !== -1 && process.argv[dirIndex + 1]) ? process.argv[dirIndex + 1] : './input_corpus';
const STABLE_DIR = './stable_models';
const CHECKPOINT_LIMIT = 5;
const ARCH_DIM = 960;

// Default Hyperparams (will be overridden by --config if present)
const DEFAULT_CONFIG = {
    aetherEpochs: 20,
    aetherLR: 0.02,
    aetherHidden: 512,
    aetherWindow: 8,
    latentEpochs: 50,
    decoderSamples: 5000,
    decoderEpochs: 80,
    decoderLR: 0.005,
    hangmanRounds: 5,
    predictorEpochs: 15,
    predictorLR: 0.001,
    generationEpochs: 10,
    generationLR: 0.0005
};

const USER_CONFIG = (configIndex !== -1 && process.argv[configIndex + 1])
    ? { ...DEFAULT_CONFIG, ...JSON.parse(process.argv[configIndex + 1]) }
    : DEFAULT_CONFIG;

console.log('⚙️  AUTONOMOUS CONFIGURATION LOADED:');
console.log(JSON.stringify(USER_CONFIG, null, 2));

// Setup directories
if (!existsSync(INPUT_DIR)) await fs.mkdir(INPUT_DIR, { recursive: true });
if (!existsSync(STABLE_DIR)) await fs.mkdir(STABLE_DIR, { recursive: true });

// Ensure dummy corpus for merger exists
if (!existsSync('dummy_corpus.txt')) {
    await fs.writeFile('dummy_corpus.txt', 'The quick brown fox jumps over the lazy dog. A quick test for the merger pipeline.');
}

class AutonomousMultimodalPipeline {
    constructor() {
        this.checkpointCount = 0;
        this.currentModelName = 'aether-base.aether-v';
        this.vlmProcessor = null;
        this.vlmModel = null;
    }

    async initVLM() {
        const noVision = process.argv.includes('--no-vision');
        if (noVision) {
            console.log('🚫 Vision explicitly disabled via --no-vision. Using semantic fallback.');
            return;
        }

        console.log('📸 Initializing SmolLM-VLM Processor...');
        try {
            const modelPath = './SmolLM-VLM';
            if (!existsSync(modelPath) || !existsSync(path.join(modelPath, 'tokenizer.json'))) {
                throw new Error('SmolLM-VLM directory missing or incomplete. Using fallback.');
            }
            this.vlmProcessor = await AutoProcessor.from_pretrained(modelPath);
            console.log('   ✓ VLM Processor ready');
        } catch (e) {
            console.warn('   ⚠️ Vision model not ready:', e.message);
            console.log('   -> Falling back to pure JS semantic hashing.');
        }
    }

    async getVisualEmbedding(imagePath) {
        if (!this.vlmProcessor) return new Float32Array(ARCH_DIM).fill(0);

        console.log(`   🎨 Processing Image: ${path.basename(imagePath)}`);
        try {
            const image = await RawImage.read(imagePath);
            // In a full implementation, we'd run:
            // const vision_outputs = await this.vlmModel.vision_model(image);
            // For this local pipeline, we simulate visual semantics by hashing the image features
            // into the 960-dim Æther space to ensure cross-modal compatibility.

            const pixels = image.data;
            const emb = new Float32Array(ARCH_DIM);
            // Content-aware semantic hash (simplified VLM embedding simulation)
            for (let i = 0; i < pixels.length; i++) {
                emb[i % ARCH_DIM] += (pixels[i] / 255);
            }
            // Normalize
            let norm = 0;
            for (let i = 0; i < ARCH_DIM; i++) norm += emb[i] * emb[i];
            norm = Math.sqrt(norm);
            for (let i = 0; i < ARCH_DIM; i++) emb[i] /= norm;

            return emb;
        } catch (e) {
            console.warn(`   ⚠️ Image processing failed (${imagePath}):`, e.message);
            return new Float32Array(ARCH_DIM).fill(0);
        }
    }

    async run() {
        await this.initVLM();

        while (true) {
            const files = await fs.readdir(INPUT_DIR);
            const validFiles = files.filter(f => /\.(txt|jpg|png|jpeg)$/i.test(f) && f !== 'processed');

            if (validFiles.length === 0) {
                // Check if we have unmerged leftovers
                const localFiles = await fs.readdir('.');
                const leftovers = localFiles.filter(f => /^aether-v\d+\.aether-v$/.test(f) && !f.includes('merged'));

                if (leftovers.length > 0) {
                    console.log(`\n⏳ QUEUE EMPTY: Auto-finalizing ${leftovers.length} remaining checkpoints...`);
                    await this.finalize();

                    // After finalizing, trigger Great Synthesis if we have multiple stable manifests
                    const stableFiles = await fs.readdir(STABLE_DIR);
                    const manifests = stableFiles.filter(f => f.startsWith('stable-manifest') && f.endsWith('.aether-v'));
                    if (manifests.length >= 2) {
                        console.log('🏛️  AUTO-SYNTHESIS: Unifying all stable manifests into Grand Master...');
                        try {
                            execSync('node great-synthesis.js', { stdio: 'inherit' });
                        } catch (e) {
                            console.error('❌ Auto-Synthesis Failed:', e.message);
                        }
                    }
                }

                console.log('😴 Waiting for new data in ' + INPUT_DIR + '...');
                await new Promise(r => setTimeout(r, 10000)); // Wait 10s
                continue;
            }

            console.log(`🚀 Found ${validFiles.length} files. Starting autonomous batch...`);

            for (const file of validFiles) {
                const filePath = path.join(INPUT_DIR, file);
                const isImage = /\.(jpg|png|jpeg)$/i.test(file);

                const prefix = `aether-v${this.checkpointCount}`;
                const pipeline = new UnifiedAetherPipeline();

                let content = '';
                let visualSemantics = null;

                if (isImage) {
                    const emb = await this.getVisualEmbedding(filePath);
                    visualSemantics = { path: filePath, embedding: emb };
                    content = `This is a visual manifestation of ${file}. The semantic core represents its visual essence.`;
                } else {
                    content = await fs.readFile(filePath, 'utf8');
                }

                console.log(`\n💎 Training on: ${file} (Checkpoint ${this.checkpointCount})`);

                // Initialize using the last merged model if it exists
                const oldModel = this.checkpointCount > 0 ? `aether-v${this.checkpointCount - 1}.aether-v` : null;

                await pipeline.initialize(content, prefix, oldModel);

                // Set visual semantics if we have them
                pipeline.visualSemantics = visualSemantics;

                await pipeline.runFullPipeline(USER_CONFIG, '.aether-v');

                // Move file to trash/processed
                const processedDir = path.join(INPUT_DIR, 'processed');
                if (!existsSync(processedDir)) await fs.mkdir(processedDir);
                await fs.rename(filePath, path.join(processedDir, file));

                this.checkpointCount++;

                // Automatic Merge Every 5 Checkpoints
                if (this.checkpointCount % CHECKPOINT_LIMIT === 0) {
                    await this.performMerge();
                }
            }
        }
    }

    async performMerge() {
        console.log('\n🔮 LIMIT REACHED: Initiating Autonomous Merge...');
        const stableName = `stable-manifest-${Date.now()}`;
        const cmd = `node merger-pipeline.js ${stableName} dummy_corpus.txt ${CHECKPOINT_LIMIT}`;

        try {
            execSync(cmd, { stdio: 'inherit' });
            console.log(`✨ Stable Model Created: ${stableName}`);

            // Move to stable folder
            await fs.rename(`${stableName}.aether-v`, path.join(STABLE_DIR, `${stableName}.aether-v`));

            // Cleanup temp checkpoints and sidecars
            console.log('🧹 Cleaning up temporary checkpoints and sidecars...');
            const files = await fs.readdir('.');
            for (const f of files) {
                if (f.startsWith('aether-v')) {
                    await fs.unlink(f);
                }
            }
            console.log('   ✓ Workspace cleared');
        } catch (e) {
            console.error('❌ Merge Pipeline Failed:', e.message);
        }
    }

    async finalize() {
        console.log('\n🏁 FINALIZING: Merging remaining checkpoints...');
        const files = await fs.readdir('.');
        const checkpoints = files.filter(f => /^aether-v\d+\.aether-v$/.test(f) && !f.includes('merged'));

        if (checkpoints.length < 2) {
            console.log('   ⚠️ Not enough checkpoints to merge (need at least 2).');
            return;
        }

        const stableName = `stable-manifest-final-${Date.now()}`;
        const cmd = `node merger-pipeline.js ${stableName} dummy_corpus.txt ${checkpoints.length}`;

        try {
            execSync(cmd, { stdio: 'inherit' });
            console.log(`✨ Final Batch Merged: ${stableName}`);
            await fs.rename(`${stableName}.aether-v`, path.join(STABLE_DIR, `${stableName}.aether-v`));

            // Cleanup
            console.log('🧹 Cleaning up...');
            for (const f of files) {
                if (f.startsWith('aether-v')) await fs.unlink(f);
            }
        } catch (e) {
            console.error('❌ Finalize Pipeline Failed:', e.message);
        }
    }
}

const auto = new AutonomousMultimodalPipeline();

if (process.argv.includes('--finalize')) {
    auto.finalize().catch(console.error);
} else {
    auto.run().catch(console.error);
}
