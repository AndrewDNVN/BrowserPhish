# BrowserPhish
Code Storage for Final Project:
This is the current code base needed for testing given a downloaded corupus from phreshphish dataset.

Notes:
how to run
node batch_process.js
node train_local.js
node evaluate.js

|File	|Purpose|
| :--- | :---: |
|batch_process.js	|Extracts heuristics from the corpus and isolates 20%|
train_local.js	|Computes bounds and trains the model
evaluate.js	|Evaluates the model over the isolated dataset
test_lat.js	|Benchmarks model for local latency
manifest.json	|Chrome Manifest V3 configuration and manifest file
content.js | content.bundle.js	Browser script creating vector for input into the model
background.js	|Service worker caching relevant data and updating the badge in browser
