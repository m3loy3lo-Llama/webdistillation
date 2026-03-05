#!/usr/bin/env node
import fs from 'fs/promises';
import path from 'path';
import { existsSync } from 'fs';
import { execSync } from 'child_process';

const STABLE_DIR = './stable_models';
const OUTPUT_PREFIX = 'GRAND-MASTER-AETHER';

async function main() {
    console.log('🏛️  INITIATING GREAT SYNTHESIS...');

    if (!existsSync(STABLE_DIR)) {
        console.error('❌ Stable models directory not found.');
        process.exit(1);
    }

    const files = await fs.readdir(STABLE_DIR);
    const manifests = files.filter(f => f.startsWith('stable-manifest') && f.endsWith('.aether-v'));

    if (manifests.length < 2) {
        console.error('   ⚠️ Not enough stable manifests to merge (need at least 2).');
        process.exit(1);
    }

    console.log(`📚 Found ${manifests.length} stable manifests for synthesis.`);

    // Temporarily copy manifests to root for merger-pipeline.js
    console.log('📋 Preparing workspace...');
    const tempPrefixes = [];
    for (const m of manifests) {
        const base = path.basename(m, '.aether-v');
        tempPrefixes.push(base);

        // Copy main model and all sidecars
        const allRelated = files.filter(f => f.startsWith(base));
        for (const f of allRelated) {
            await fs.copyFile(path.join(STABLE_DIR, f), f);
        }
    }

    console.log('🔥 Running Master Merger...');
    const cmd = `node merger-pipeline.js ${OUTPUT_PREFIX} dummy_corpus.txt ${manifests.length}`;

    try {
        execSync(cmd, { stdio: 'inherit' });
        console.log(`\n👑 GREAT SYNTHESIS COMPLETE: ${OUTPUT_PREFIX}.aether-v`);
    } catch (e) {
        console.error('❌ Great Synthesis Failed:', e.message);
    } finally {
        console.log('🧹 Cleaning up workspace...');
        for (const base of tempPrefixes) {
            const workspaceFiles = await fs.readdir('.');
            for (const f of workspaceFiles) {
                if (f.startsWith(base)) {
                    await fs.unlink(f);
                }
            }
        }
    }
}

main().catch(console.error);
