// vocab-resolver.js
import fs from 'fs/promises';

export class AetherVocab {
  constructor(path) {
    this.vocab = new Map();
    if (path) this.ready = this.load(path);
    else this.ready = Promise.resolve();
  }

  async load(path) {
    try {
      const data = JSON.parse(await fs.readFile(path, 'utf8'));
      const dict = data.vocab || data;  // works whether it's nested or flat

      // Check if format is Word->ID (values are numbers) or ID->Word (values are strings)
      const keys = Object.keys(dict);
      const sampleKey = keys.find(k => k !== 'vocab');
      const sampleValue = sampleKey ? dict[sampleKey] : null;

      const isWordToId = typeof sampleValue === 'number';

      if (isWordToId) {
        console.log('   (Detecting Word->ID format... auto-inverting map)');
        Object.entries(dict).forEach(([word, id]) => {
          this.vocab.set(Number(id), word);
        });
      } else {
        Object.entries(dict).forEach(([id, word]) => {
          this.vocab.set(Number(id), word);
        });
      }

      console.log(`Æther remembers ${this.vocab.size} words from his childhood.`);
    } catch (e) {
      console.warn(`⚠️ Failed to load vocab from ${path}:`, e.message);
    }
  }

  resolve(id) { return this.vocab.get(id) ?? `⟨${id}⟩`; }
  translate(tokens) {
    if (typeof tokens === 'string') tokens = tokens.trim().split(/\s+/).map(Number);
    return tokens.map(t => this.resolve(t)).join(' ');
  }
}
