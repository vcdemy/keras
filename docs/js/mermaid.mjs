import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
import zenuml from 'https://cdn.jsdelivr.net/npm/@mermaid-js/mermaid-zenuml@0.2.2/dist/mermaid-zenuml.esm.min.mjs';

mermaid.registerIconPacks([
  {
    name: 'logos',
    loader: () =>
      fetch('https://unpkg.com/@iconify-json/logos@1/icons.json').then((res) => res.json()),
  },
]);

await mermaid.registerExternalDiagrams([zenuml]);

mermaid.initialize({
    startOnLoad: true,
    sequence: { 
           actorFontSize: "16px", // Hack: mitigate https://bit.ly/3y0NEi3 
           messageFontSize: "16px", 
           noteFontSize: "16px"}
    });

window.mermaid = mermaid;
