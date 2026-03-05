/**
 * B3 ROTARY UTILITY
 * Implements Rotary Positional Embeddings (RoPE) for SmolLM2 (Llama)
 */

class B3RotaryUtility {
    constructor(config = {}) {
        this.dim = config.dim || 64; // Head dimension (960 / 15)
        this.base = config.base || 100000;
        this.maxSeqLen = config.maxSeqLen || 2048;
        this.invFreq = new Float32Array(this.dim / 2);

        for (let i = 0; i < this.dim; i += 2) {
            this.invFreq[i / 2] = 1.0 / Math.pow(this.base, i / this.dim);
        }

        this.sinCache = null;
        this.cosCache = null;
    }

    /**
     * Precompute sin/cos cache for a given sequence length
     */
    precompute(seqLen) {
        if (this.sinCache && this.sinCache.length >= seqLen) return;

        this.sinCache = new Float32Array(seqLen * (this.dim / 2));
        this.cosCache = new Float32Array(seqLen * (this.dim / 2));

        for (let pos = 0; pos < seqLen; pos++) {
            for (let i = 0; i < this.dim / 2; i++) {
                const angle = pos * this.invFreq[i];
                this.sinCache[pos * (this.dim / 2) + i] = Math.sin(angle);
                this.cosCache[pos * (this.dim / 2) + i] = Math.cos(angle);
            }
        }
    }

    /**
     * Apply RoPE to a vector
     * Assume x is a flat Float32Array of size [seqLen, numHeads, headDim]
     */
    apply(x, seqLen, numHeads) {
        this.precompute(seqLen);
        const headDim = this.dim;
        const halfDim = headDim / 2;

        for (let p = 0; p < seqLen; p++) {
            const sinPos = p * halfDim;
            const cosPos = p * halfDim;

            for (let h = 0; h < numHeads; h++) {
                const headOffset = (p * numHeads + h) * headDim;

                for (let i = 0; i < halfDim; i++) {
                    const x1 = x[headOffset + i];
                    const x2 = x[headOffset + i + halfDim];

                    const sin = this.sinCache[sinPos + i];
                    const cos = this.cosCache[cosPos + i];

                    // Standard Llama rotation: [x1, x2] -> [x1*cos - x2*sin, x1*sin + x2*cos]
                    // Note: Some implementations use [x1, x2, x3, x4] -> [x1*cos - x2*sin, x2*cos + x1*sin, ...]
                    // Llama usually does [x_i, x_{i+d/2}]
                    x[headOffset + i] = x1 * cos - x2 * sin;
                    x[headOffset + i + halfDim] = x1 * sin + x2 * cos;
                }
            }
        }
        return x;
    }

    /**
     * Inverse RoPE (Rotate back)
     */
    unapply(x, seqLen, numHeads) {
        this.precompute(seqLen);
        const headDim = this.dim;
        const halfDim = headDim / 2;

        for (let p = 0; p < seqLen; p++) {
            const sinPos = p * halfDim;
            const cosPos = p * halfDim;

            for (let h = 0; h < numHeads; h++) {
                const headOffset = (p * numHeads + h) * headDim;

                for (let i = 0; i < halfDim; i++) {
                    const x1 = x[headOffset + i];
                    const x2 = x[headOffset + i + halfDim];

                    const sin = this.sinCache[sinPos + i];
                    const cos = this.cosCache[cosPos + i];

                    // To invert, we use -angle: sin(-a) = -sin(a), cos(-a) = cos(a)
                    // [x1, x2] -> [x1*cos + x2*sin, -x1*sin + x2*cos]
                    x[headOffset + i] = x1 * cos + x2 * sin;
                    x[headOffset + i + halfDim] = -x1 * sin + x2 * cos;
                }
            }
        }
        return x;
    }
}

export default B3RotaryUtility;
