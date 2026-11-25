const fs = require('fs');
const readline = require('readline');
const { JSDOM, VirtualConsole } = require('jsdom');
const parse5 = require('parse5');

//updated from ins feedback and error correction
const CONFIG = {
  DATASET_PATH: './phreshphish_data/train.jsonl',
  DEV_OUTPUT_PATH: './dataset.json',           
  UNTOUCHED_TEST_PATH: './untouched_test.json',
  UNTOUCHED_SPLIT: 0.2,
  MAX_SAMPLES: 40000 // Adjust as needed
};

// Create a virtual console to swallow CSS/HTML parsing errors from malformed sites
const virtualConsole = new VirtualConsole();
virtualConsole.on("error", () => {});
virtualConsole.on("jsdomError", () => {});

// shuffle 
function shuffleArray(array) {
  for (let i = array.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    // nice little bit of JS for swapping 
    [array[i], array[j]] = [array[j], array[i]];
  }
}

function extractFeaturesFromHtml(htmlString) {
  let parseErrorCount = 0;
  const uniqueErrorCodes = new Set();

  parse5.parse(htmlString, {
    onParseError: (err) => {
      parseErrorCount++;
      if (err && err.code) {
        uniqueErrorCodes.add(err.code);
      }
    }
  });
  const distinctParseErrors = uniqueErrorCodes.size;

  const dom = new JSDOM(htmlString, { virtualConsole });
  const document = dom.window.document;

  const iframes = document.querySelectorAll('iframe');
  let hiddenIframes = 0;
  iframes.forEach(iframe => {
    const style = dom.window.getComputedStyle(iframe);
    const isZeroDimension = (iframe.getAttribute('width') === '0' || iframe.getAttribute('height') === '0');
    const isHiddenCSS = (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0');
    const inLineStyle = (style.width === '0px' || style.height === '0px');
    if (isZeroDimension || isHiddenCSS || inLineStyle) {
      hiddenIframes++;
    }
  });

  const scriptCount = document.querySelectorAll('script').length;
  const domElementCount = document.getElementsByTagName('*').length;
  const passwordInputs = document.querySelectorAll('input[type="password"]').length;
  const emptyLinks = document.querySelectorAll('a[href="#"], a[href=""], a[href^="javascript:"]').length;
  const suspiciousForms = document.querySelectorAll('form[action=""], form[action="#"], form:not([action])').length;

  dom.window.close();

  return [
    hiddenIframes,
    scriptCount,
    domElementCount,
    passwordInputs,
    emptyLinks,
    suspiciousForms,
    parseErrorCount,
    distinctParseErrors
  ];
}

async function buildDataset() {
  const features = [];
  if (!fs.existsSync(CONFIG.DATASET_PATH)) {
    console.error(`Dataset file not found: ${CONFIG.DATASET_PATH}`);
    return;
  }
  console.log(`Parsing dataset: ${CONFIG.DATASET_PATH}...`);
  const rl = readline.createInterface({
    input: fs.createReadStream(CONFIG.DATASET_PATH),
    crlfDelay: Infinity
  });

  let count = 0;
  for await (const line of rl) {
    if (count >= CONFIG.MAX_SAMPLES) break;
    try {
      const data = JSON.parse(line);
      if (data.html && data.label) {
        const vector = extractFeaturesFromHtml(data.html);
        const label = (data.label === 'phish') ? 1 : 0;
        features.push({ input: vector, label: label });
        count++;
      }
    } catch (err) {
      // skip malformed JSON
    }
  }

  // Shuffle data sets due to project restructuring and error correction
  shuffleArray(features);

  // build distinct feature sets
  const untouchedSize = Math.floor(features.length * CONFIG.UNTOUCHED_SPLIT);
  const devSamples = features.slice(0, features.length - untouchedSize);
  const untouchedSamples = features.slice(features.length - untouchedSize);

  fs.writeFileSync(CONFIG.DEV_OUTPUT_PATH, JSON.stringify(devSamples, null, 2));
  fs.writeFileSync(CONFIG.UNTOUCHED_TEST_PATH, JSON.stringify(untouchedSamples, null, 2));

  console.log(`Generated ${CONFIG.DEV_OUTPUT_PATH} (${devSamples.length} dev samples) and ${CONFIG.UNTOUCHED_TEST_PATH} (${untouchedSamples.length} untouched test samples).`);
}

buildDataset();
