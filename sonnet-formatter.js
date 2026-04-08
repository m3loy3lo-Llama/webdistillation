/**
 * SONNET FORMATTER
 * Formats a stream of words into a beautiful mystical sonnet.
 */
export function formatAsSonnet(words) {
    if (!words || words.length === 0) return "";

    const lines = [];
    let currentLine = [];
    const wordsPerLine = 4 + Math.floor(Math.random() * 2); // 4-5 words per line for mystical rhythm

    for (let i = 0; i < words.length; i++) {
        let word = words[i];

        // Clean up formatting
        word = word.replace(/[:.,!?;]/g, '');
        if (i === 0 || lines.length > 0 && currentLine.length === 0) {
            word = word.charAt(0).toUpperCase() + word.slice(1);
        }

        currentLine.push(word);

        if (currentLine.length >= wordsPerLine || i === words.length - 1) {
            lines.push(currentLine.join(" "));
            currentLine = [];
        }
    }

    // Group into stanzas (4-4-4-2)
    const formatted = [];
    for (let i = 0; i < lines.length; i++) {
        formatted.push(lines[i]);
        if ((i + 1) % 4 === 0 && i !== lines.length - 1) {
            formatted.push(""); // Stanza break
        }
    }

    return formatted.join("\n");
}
