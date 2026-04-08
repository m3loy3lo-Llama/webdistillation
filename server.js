import http from 'http';
import { initModel, generateAetherResponse } from './chat.js';
import { UnifiedAetherPipeline } from './continual-training.js';
import fs from 'fs/promises';
import { exec, spawn } from 'child_process';
import { promisify } from 'util';

const execAsync = promisify(exec);
let autoProcess = null;

const PORT = process.env.PORT || 3000;

// SSE State
const clients = new Map();
function broadcast(data) {
    const payload = `data: ${JSON.stringify(data)}\n\n`;
    clients.forEach(client => client.write(payload));
}

const server = http.createServer(async (req, res) => {
    // Set CORS headers
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');

    if (req.method === 'OPTIONS') {
        res.writeHead(204);
        res.end();
        return;
    }

    if (req.url === '/' && req.method === 'GET') {
        try {
            const content = await fs.readFile('./index.html', 'utf8');
            res.writeHead(200, { 'Content-Type': 'text/html' });
            res.end(content);
        } catch (error) {
            res.writeHead(500, { 'Content-Type': 'text/plain' });
            res.end('Error loading index.html');
        }
        return;
    }

    if (req.url === '/chat' && req.method === 'POST') {
        let body = '';
        req.on('data', chunk => {
            body += chunk.toString();
        });

        req.on('end', async () => {
            try {
                const { messages, aetherModel, params } = JSON.parse(body);
                if (!messages || !Array.isArray(messages)) {
                    res.writeHead(400, { 'Content-Type': 'application/json' });
                    res.end(JSON.stringify({ error: 'Invalid messages format' }));
                    return;
                }

                // Default to a default model if not provided
                let modelToUse = aetherModel || 'aether-v9.aether-v';
                if (!modelToUse.endsWith('.json') && !modelToUse.endsWith('.aether-v')) {
                    modelToUse += '.aether-v';
                }
                console.log(`🔮 Using Æther Mode with model: ${modelToUse} with params: ${JSON.stringify(params)}`);
                // (Optional) Project Context Scanning: Inject small snippets of local files if enabled
                let supplementalContext = "";
                if (params?.useProjectContext) {
                    try {
                        const files = await fs.readdir('.');
                        // Look for key documents (txt, md) to provide "ambient" awareness
                        const candidates = files.filter(f => (f.endsWith('.txt') || f.endsWith('.md')) && !f.includes('package'));
                        for (const f of candidates.slice(0, 3)) { // Limit to 3 files for stability
                            const body = await fs.readFile(f, 'utf8');
                            supplementalContext += `\n[Context from ${f}]: ${body.slice(0, 500)}...\n`;
                        }
                    } catch (e) {
                        console.warn('   ⚠️ Context scan failed:', e.message);
                    }
                }

                const response = await generateAetherResponse(messages, modelToUse, { ...params, supplementalContext });
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ response }));
            } catch (error) {
                console.error('Server error:', error);
                res.writeHead(500, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ error: error.message }));
            }
        });
    } else if (req.url === '/progress' && req.method === 'GET') {
        res.writeHead(200, {
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive'
        });

        const clientId = Date.now();
        clients.set(clientId, res);
        console.log(`📡 Client connected to progress stream: ${clientId}`);

        req.on('close', () => {
            clients.delete(clientId);
            console.log(`🔌 Client disconnected from progress stream: ${clientId}`);
        });
        return;
    } else if (req.url.startsWith('/detect-teacher') && req.method === 'GET') {
        try {
            const urlParams = new URLSearchParams(req.url.split('?')[1]);
            const prefix = urlParams.get('prefix') || 'aether';

            const files = await fs.readdir('.');
            // Find files that match prefix and look like versions
            // e.g., aether-v9.aether-v, aether-v8.json
            const candidates = files.filter(f => f.startsWith(prefix) && (f.endsWith('.aether-v') || f.endsWith('.json')));

            if (candidates.length === 0) {
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ latestModel: null }));
                return;
            }

            // Simple heuristic to sort candidates. 
            // We'll try to extract version numbers or just use file modification time.
            // Using mtime is safer for "latest".
            const annotated = await Promise.all(candidates.map(async f => {
                const stat = await fs.stat(f);
                return { name: f, time: stat.mtimeMs };
            }));

            annotated.sort((a, b) => b.time - a.time); // Descending order

            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ latestModel: annotated[0].name }));

        } catch (error) {
            console.error('Detection error:', error);
            res.writeHead(500, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: error.message }));
        }
    } else if (req.url === '/distill' && req.method === 'POST') {
        let body = '';
        req.on('data', chunk => {
            body += chunk.toString();
        });

        req.on('end', async () => {
            try {
                const { content, filename, params } = JSON.parse(body);
                if (!content) {
                    res.writeHead(400, { 'Content-Type': 'application/json' });
                    res.end(JSON.stringify({ error: 'No content provided' }));
                    return;
                }

                const prefix = params?.prefix || filename.replace('.txt', '');
                const oldModel = params?.oldModel || './aether-v9.aether-v';
                const extension = params?.extension || '.aether-v'; // Get extension

                console.log(`🧪 Starting UNIFIED distillation for ${filename}...`);
                console.log(`   Prefix: ${prefix}, Extension: ${extension}`);

                const pipeline = new UnifiedAetherPipeline();
                pipeline.targetExtension = extension; // Inject extension preference

                // Pass content directly, no temp file!
                await pipeline.initialize(content, prefix, oldModel);

                // Run pipeline with real progress reporting
                await pipeline.runFullPipeline({
                    ...params,
                    epochs: params.aetherEpochs,
                    learningRate: params.aetherLR,
                    hiddenSize: params.aetherHidden,
                    windowSize: params.aetherWindow,
                    onProgress: (phase, progress, status, payload = {}) => {
                        broadcast({ phase, progress, status, ...payload });
                    }
                }, extension); // Pass extension down

                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({
                    success: true,
                    message: 'Unified Distillation complete!',
                    modelPath: `${prefix}${extension}`
                }));
            } catch (error) {
                console.error('Distillation error:', error);
                broadcast({ error: error.message });
                res.writeHead(500, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ error: error.message }));
            }
        });
    } else if (req.url === '/merge' && req.method === 'POST') {
        let body = '';
        req.on('data', chunk => {
            body += chunk.toString();
        });

        req.on('end', async () => {
            try {
                const { prefix, count, corpusPath, params } = JSON.parse(body);
                console.log(`💎 Starting SYNTHESIS for prefix: ${prefix} (${count} checkpoints)...`);
                broadcast({ phase: 'Synthesis', progress: 10, status: 'Detecting checkpoints for synthesis...' });

                const modelList = params?.models ? params.models.join(',') : '';
                const extension = params?.extension || '.aether-v';

                // Switch to spawn to avoid maxBuffer limits and allow real-time output
                const args = ['merger-pipeline.js', prefix, corpusPath, count.toString(), modelList, extension];
                const mergeProcess = spawn('node', args);

                broadcast({ phase: 'Synthesis', progress: 30, status: 'Merging neural layers (Averaging Weights)...' });

                mergeProcess.stdout.on('data', (data) => {
                    const output = data.toString().trim();
                    if (output) {
                        console.log(`[Merge STDOUT]: ${output}`);
                        broadcast({ phase: 'Synthesis', status: output });
                    }
                });

                mergeProcess.stderr.on('data', (data) => {
                    const errorOutput = data.toString().trim();
                    if (errorOutput) {
                        console.error(`[Merge STDERR]: ${errorOutput}`);
                        // Don't broadcast every stderr line as an error unless it's a real crash
                        if (errorOutput.toLowerCase().includes('error')) {
                            broadcast({ phase: 'Synthesis', status: `⚠️ ${errorOutput}` });
                        }
                    }
                });

                mergeProcess.on('close', (code) => {
                    if (code === 0) {
                        broadcast({ phase: 'Synthesis', progress: 100, status: 'Synthesis complete! ✨' });
                        res.writeHead(200, { 'Content-Type': 'application/json' });
                        res.end(JSON.stringify({
                            success: true,
                            message: 'Synthesis complete!',
                            modelPath: `${prefix}${extension}`
                        }));
                    } else {
                        const errorMsg = `Merge process exited with code ${code}`;
                        console.error(errorMsg);
                        broadcast({ phase: 'Synthesis', error: errorMsg });
                        if (!res.writableEnded) {
                            res.writeHead(500, { 'Content-Type': 'application/json' });
                            res.end(JSON.stringify({ error: errorMsg }));
                        }
                    }
                });

                mergeProcess.on('error', (err) => {
                    console.error('Failed to start merge process:', err);
                    broadcast({ phase: 'Synthesis', error: err.message });
                    if (!res.writableEnded) {
                        res.writeHead(500, { 'Content-Type': 'application/json' });
                        res.end(JSON.stringify({ error: err.message }));
                    }
                });
            } catch (error) {
                console.error('Merge endpoint entry error:', error);
                broadcast({ error: error.message });
                if (!res.writableEnded) {
                    res.writeHead(500, { 'Content-Type': 'application/json' });
                    res.end(JSON.stringify({ error: error.message }));
                }
            }
        });
    } else if (req.url === '/start-autonomous' && req.method === 'POST') {
        if (autoProcess) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'Autonomous loop already running.' }));
            return;
        }

        let body = '';
        req.on('data', chunk => body += chunk);
        req.on('end', () => {
            const params = JSON.parse(body);
            const args = ['autonomous-pipeline.js'];
            if (params.noVision) args.push('--no-vision');
            if (params.inputDir) {
                args.push('--dir');
                args.push(params.inputDir);
            }
            if (params.params) {
                args.push('--config');
                args.push(JSON.stringify(params.params));
            }

            autoProcess = spawn('node', args);
            console.log('♾️  Autonomous Loop Started');

            autoProcess.stdout.on('data', (data) => {
                const line = data.toString().trim();
                if (line) broadcast({ phase: 'Autonomous', status: line });
            });

            autoProcess.stderr.on('data', (data) => {
                console.error(`Autonomous Error: ${data}`);
            });

            autoProcess.on('close', (code) => {
                console.log(`Autonomous Loop Stopped (Code ${code})`);
                autoProcess = null;
                broadcast({ phase: 'Autonomous', status: 'Loop Stopped' });
            });

            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ status: 'started' }));
        });
    } else if (req.url === '/stop-autonomous' && req.method === 'POST') {
        if (autoProcess) {
            autoProcess.kill();
            autoProcess = null;
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ status: 'stopped' }));
        } else {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'No loop running.' }));
        }
    } else if (req.url === '/autonomous-status' && req.method === 'GET') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ active: !!autoProcess }));
    } else if (req.url === '/finalize-autonomous' && req.method === 'POST') {
        if (autoProcess) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'Stop the loop before finalizing.' }));
            return;
        }
        const finalizeProc = spawn('node', ['autonomous-pipeline.js', '--finalize']);
        finalizeProc.stdout.on('data', (data) => broadcast({ phase: 'Autonomous', status: data.toString().trim() }));
        finalizeProc.on('close', () => broadcast({ phase: 'Autonomous', status: 'Batch Finalized ✅' }));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'finalizing' }));
    } else if (req.url === '/great-synthesis' && req.method === 'POST') {
        const synthProc = spawn('node', ['great-synthesis.js']);
        synthProc.stdout.on('data', (data) => broadcast({ phase: 'Autonomous', status: data.toString().trim() }));
        synthProc.on('close', () => broadcast({ phase: 'Autonomous', status: 'Great Synthesis Complete 🏛️' }));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'synthesizing' }));
    } else if (req.url === '/test-vision' && req.method === 'POST') {
        const visionProc = spawn('node', ['test-vision.js']);
        visionProc.stdout.on('data', (data) => broadcast({ phase: 'Autonomous', status: data.toString().trim() }));
        visionProc.on('close', () => broadcast({ phase: 'Autonomous', status: 'Vision Test Complete 📸' }));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'testing_vision' }));
    } else if (req.url === '/models' && req.method === 'GET') {
        try {
            const files = await fs.readdir('.');
            const models = files.filter(f => f.endsWith('.aether-v') || f.endsWith('.json'))
                .filter(f => !f.includes('package') && !f.includes('own-vocab') && !f.includes('gpt-to-own') && !f.includes('cache') && !f.includes('temp') && !f.includes('-latent') && !f.includes('-grammar') && !f.includes('-textgen') && !f.includes('-predictor') && !f.includes('-aether-core') && !f.includes('-decoder') && !f.includes('-structure'));

            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ models }));
        } catch (error) {
            console.error('Error fetching models:', error);
            res.writeHead(500, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: error.message }));
        }
    } else {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'Not Found' }));
    }
});

// Warm up the model
console.log('System warming up...');
initModel().then(() => {
    server.listen(PORT, () => {
        console.log(`Server running at http://localhost:${PORT}/`);
        console.log('Ready for chat requests on /chat');
    });
}).catch(err => {
    console.error('Failed to start server due to model init failure:', err);
    process.exit(1);
});
