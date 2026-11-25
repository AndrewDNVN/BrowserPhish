
//browser based feature extract to pass to model
//very similar to batch_process.js
// will need bundle via npx esbuild content.js --bundle --outfile=content.bundle.js

//needed for 2 features
const parse5 = require('parse5');

function extractFeatures() {

  //standard extraction flow
  const htmlString = document.documentElement ? document.documentElement.outerHTML : '';

  let parseErrorCount = 0;
  let hiddenIframes = 0;
  // needs to be a set
  const uniqueErrorCodes = new Set();

  //given that parse 5 is bundled into content.bundle.js
  parse5.parse(htmlString, {
    onParseError: (err) => {
      parseErrorCount++;
      if (err && err.code) {
        uniqueErrorCodes.add(err.code);
      }
    }
  });
  
  const distinctParseErrors = uniqueErrorCodes.size;

  const iframes = document.querySelectorAll('iframe');
  
  iframes.forEach(iframe => {
    // browser diff
    const style = window.getComputedStyle(iframe);
    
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

  // extend to 8 features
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

// further fleshed out analysis
function runEndToEndAnalysis() {
  const tStart = performance.now();
  const features = extractFeatures();
  const tExtractDone = performance.now();
  const extractionLatencyMs = tExtractDone - tStart;

  chrome.runtime.sendMessage(
    {
      type: 'ANALYZE_DOM',
      features: features,
      extractionLatencyMs: extractionLatencyMs
    },
    (response) => {
      const tEnd = performance.now();
      const totalEndToEndMs = tEnd - tStart;

      //surface error
      if (chrome.runtime.lastError || !response || response.status === 'error') {
        console.error(
          'BrowserPhish Error:',
          chrome.runtime.lastError ? chrome.runtime.lastError.message : response
        );
        return;
      }

      const inferenceMs = response.infLatTime || 0;
      const ipcOverheadMs = Math.max(0, totalEndToEndMs - extractionLatencyMs - inferenceMs);

      //data for logging
      console.log(
        `[BrowserPhish E2E] Phish: ${response.isPhishing} | Score: ${response.score.toFixed(4)} | ` +
        `DOM Extract: ${extractionLatencyMs.toFixed(3)} ms | ` +
        `SW Inference: ${inferenceMs.toFixed(3)} ms | ` +
        `IPC Overhead: ${ipcOverheadMs.toFixed(3)} ms | ` +
        `Total E2E: ${totalEndToEndMs.toFixed(3)} ms | ` +
        `Features: [${features.join(', ')}]`
      );
    }
  );
}

runEndToEndAnalysis();