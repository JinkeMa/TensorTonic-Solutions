## Why limit the window

During generation, every attention layer stores a key and a value vector for every token it has seen, called the KV cache. With full attention it grows with the length of the text. A sliding window keeps only the last w tokens, so the cache stops growing once the text is longer than the window.

## Reach grows with depth

One window layer sees w tokens back. The next layer sees w tokens back from tokens that already saw w tokens back, so information can travel about $L \times (w - 1)$ positions through $L$ layers. Mistral's paper uses this argument for its 4096 window. The catch is that each hop must carry the information forward, which a model does not always learn.

## In practice

Longformer (Beltagy, Peters and Cohan, 2020) combined a sliding window with a few global tokens. Gemma 2 alternates window layers with full layers 1 to 1, with a 4096 window; Gemma 3 uses 5 window layers for every full layer, with a 1024 window.