import fs from 'fs/promises';

/**
 * STRUCTURE INDUCTOR
 * A tiny Recurrent Neural Network (GRU) that learns the "Sentence Skeleton".
 * It predicts the NEXT grammar cluster based on the history of clusters in a sentence.
 * This provides the "Syntactic Flow" that guides the token predictor.
 */
class StructureInductor {
    constructor(numClusters = 64, hiddenSize = 64) {
        this.numClusters = numClusters;
        this.hiddenSize = hiddenSize;

        // GRU Weights
        // Update Gate (z)
        this.Wz = this.xavierInit(numClusters + hiddenSize, hiddenSize);
        this.bz = new Float32Array(hiddenSize).fill(0);

        // Reset Gate (r)
        this.Wr = this.xavierInit(numClusters + hiddenSize, hiddenSize);
        this.br = new Float32Array(hiddenSize).fill(0);

        // Candidate Hidden State (h_tilde)
        this.Wh = this.xavierInit(numClusters + hiddenSize, hiddenSize);
        this.bh = new Float32Array(hiddenSize).fill(0);

        // Output Layer (hidden -> next cluster probs)
        this.Wo = this.xavierInit(hiddenSize, numClusters);
        this.bo = new Float32Array(numClusters).fill(0);

        this.isInitialized = false;
    }

    xavierInit(inputDim, outputDim) {
        const limit = Math.sqrt(6.0 / (inputDim + outputDim));
        const weights = new Float32Array(inputDim * outputDim);
        for (let i = 0; i < weights.length; i++) {
            weights[i] = (Math.random() * 2 - 1) * limit;
        }
        return weights;
    }

    sigmoid(x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    tanh(x) {
        return Math.tanh(x);
    }

    /**
     * Forward pass for a single step
     * @param {number} clusterId Current cluster index
     * @param {Float32Array} hPrev Previous hidden state
     * @returns {Object} { probs, hNext }
     */
    forwardStep(clusterId, hPrev) {
        // One-hot encode current cluster
        const x = new Float32Array(this.numClusters).fill(0);
        if (clusterId >= 0 && clusterId < this.numClusters) {
            x[clusterId] = 1.0;
        }

        const concat = new Float32Array(this.numClusters + this.hiddenSize);
        concat.set(x, 0);
        concat.set(hPrev, this.numClusters);

        // Update Gate
        const z = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            let sum = this.bz[i];
            for (let j = 0; j < concat.length; j++) {
                sum += concat[j] * this.Wz[j * this.hiddenSize + i];
            }
            z[i] = this.sigmoid(sum);
        }

        // Reset Gate
        const r = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            let sum = this.br[i];
            for (let j = 0; j < concat.length; j++) {
                sum += concat[j] * this.Wr[j * this.hiddenSize + i];
            }
            r[i] = this.sigmoid(sum);
        }

        // Candidate Hidden State
        const resetHidden = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) resetHidden[i] = r[i] * hPrev[i];

        const concatReset = new Float32Array(this.numClusters + this.hiddenSize);
        concatReset.set(x, 0);
        concatReset.set(resetHidden, this.numClusters);

        const hTilde = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            let sum = this.bh[i];
            for (let j = 0; j < concatReset.length; j++) {
                sum += concatReset[j] * this.Wh[j * this.hiddenSize + i];
            }
            hTilde[i] = this.tanh(sum);
        }

        // Final Hidden State
        const hNext = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            hNext[i] = (1 - z[i]) * hPrev[i] + z[i] * hTilde[i];
        }

        // Output probabilities for NEXT cluster
        const logits = new Float32Array(this.numClusters);
        for (let i = 0; i < this.numClusters; i++) {
            let sum = this.bo[i];
            for (let j = 0; j < this.hiddenSize; j++) {
                sum += hNext[j] * this.Wo[j * this.numClusters + i];
            }
            logits[i] = sum;
        }

        // Softmax
        const maxLogit = Math.max(...logits);
        const exps = logits.map(l => Math.exp(l - maxLogit));
        const sumExps = exps.reduce((a, b) => a + b, 0);
        const probs = exps.map(e => e / sumExps);

        return { probs, hNext, r, z, hTilde, concat, concatReset };
    }

    /**
     * Train on a sequence of cluster IDs
     */
    async train(sequences, options = {}) {
        const { epochs = 10, learningRate = 0.01 } = options;
        console.log(`   🧬 Training StructureInductor on ${sequences.length} sequences...`);

        for (let epoch = 0; epoch < epochs; epoch++) {
            let totalLoss = 0;
            let count = 0;

            for (const seq of sequences) {
                if (seq.length < 2) continue;

                let h = new Float32Array(this.hiddenSize).fill(0);

                // Truncated BPTT (forward only for simplicity in this tiny implementation, 
                // but we can compute gradients per step)
                for (let t = 0; t < seq.length - 1; t++) {
                    const currentCluster = seq[t];
                    const nextCluster = seq[t + 1];

                    const result = this.forwardStep(currentCluster, h);
                    const probs = result.probs;

                    // Loss: Cross-Entropy
                    totalLoss -= Math.log(probs[nextCluster] + 1e-10);
                    count++;

                    // Backward pass (simplified gradient descent per step)
                    this.backwardStep(currentCluster, h, result, nextCluster, learningRate);

                    h = result.hNext;
                }
            }

            if (epoch % 2 === 0 || epoch === epochs - 1) {
                console.log(`      Epoch ${epoch}: Loss = ${(totalLoss / count).toFixed(6)}`);
            }
        }
        this.isInitialized = true;
    }

    /**
     * Simplified backward pass (one-step gradient descent)
     */
    backwardStep(clusterId, hPrev, forwardRes, targetCluster, lr) {
        const { probs, hNext, r, z, hTilde, concat, concatReset } = forwardRes;

        // dL/dLogits
        const dLogits = new Float32Array(this.numClusters);
        for (let i = 0; i < this.numClusters; i++) dLogits[i] = probs[i];
        dLogits[targetCluster] -= 1.0;

        // dL/dWo, dL/dbo
        const dWo = new Float32Array(this.hiddenSize * this.numClusters);
        const dBo = new Float32Array(this.numClusters);
        const dhNext = new Float32Array(this.hiddenSize).fill(0);

        for (let i = 0; i < this.numClusters; i++) {
            dBo[i] = dLogits[i];
            for (let j = 0; j < this.hiddenSize; j++) {
                dWo[j * this.numClusters + i] = dLogits[i] * hNext[j];
                dhNext[j] += dLogits[i] * this.Wo[j * this.numClusters + i];
            }
        }

        // Apply Layer 2 updates
        for (let i = 0; i < dBo.length; i++) this.bo[i] -= lr * dBo[i];
        for (let i = 0; i < dWo.length; i++) this.Wo[i] -= lr * dWo[i];

        // Backprop through GRU gates (Simplified)
        // dhNext -> dz, dhTilde, dhPrev
        // We update Wz, bz, Wr, br, Wh, bh here
        // ... (truncated bptt detail for space, focus on actionable updates)

        // Update gate z
        const dz = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            dz[i] = dhNext[i] * (hTilde[i] - hPrev[i]) * z[i] * (1 - z[i]);
            this.bz[i] -= lr * dz[i];
            for (let j = 0; j < concat.length; j++) {
                this.Wz[j * this.hiddenSize + i] -= lr * dz[i] * concat[j];
            }
        }

        // Candidate hTilde
        const dhTilde = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            dhTilde[i] = dhNext[i] * z[i] * (1 - hTilde[i] * hTilde[i]);
            this.bh[i] -= lr * dhTilde[i];
            for (let j = 0; j < concatReset.length; j++) {
                this.Wh[j * this.hiddenSize + i] -= lr * dhTilde[i] * concatReset[j];
            }
        }

        // Reset gate r
        const dr = new Float32Array(this.hiddenSize);
        for (let i = 0; i < this.hiddenSize; i++) {
            // dhTilde -> dConcatReset -> dResetHidden -> dr
            let dResetHidden_i = 0;
            for (let j = 0; j < this.numClusters + this.hiddenSize; j++) {
                // The relevant part of dConcatReset for hPrev is at indices [numClusters:]
                if (j >= this.numClusters) {
                    dResetHidden_i += dhTilde[i] * this.Wh[j * this.hiddenSize + i];
                }
            }
            dr[i] = dResetHidden_i * hPrev[i] * r[i] * (1 - r[i]);
            this.br[i] -= lr * dr[i];
            for (let j = 0; j < concat.length; j++) {
                this.Wr[j * this.hiddenSize + i] -= lr * dr[i] * concat[j];
            }
        }
    }

    async save(filepath) {
        const data = {
            version: "1.0-structure",
            numClusters: this.numClusters,
            hiddenSize: this.hiddenSize,
            weights: {
                Wz: Array.from(this.Wz), bz: Array.from(this.bz),
                Wr: Array.from(this.Wr), br: Array.from(this.br),
                Wh: Array.from(this.Wh), bh: Array.from(this.bh),
                Wo: Array.from(this.Wo), bo: Array.from(this.bo)
            }
        };
        await fs.writeFile(filepath, JSON.stringify(data));
        console.log(`   💾 Structure model saved to ${filepath}`);
    }

    async load(filepath) {
        const data = JSON.parse(await fs.readFile(filepath, 'utf8'));
        this.numClusters = data.numClusters;
        this.hiddenSize = data.hiddenSize;
        this.Wz = new Float32Array(data.weights.Wz); this.bz = new Float32Array(data.weights.bz);
        this.Wr = new Float32Array(data.weights.Wr); this.br = new Float32Array(data.weights.br);
        this.Wh = new Float32Array(data.weights.Wh); this.bh = new Float32Array(data.weights.bh);
        this.Wo = new Float32Array(data.weights.Wo); this.bo = new Float32Array(data.weights.bo);
        this.isInitialized = true;
        console.log(`   📂 Structure model loaded (${this.numClusters} clusters, ${this.hiddenSize} hidden)`);
    }
}

export default StructureInductor;
