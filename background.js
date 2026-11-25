importScripts('tf.min.js');

// from peer feedback about loading the model 'as if it could disapper' - Manzar Chaudhary
const IDB_MODEL_URL = 'indexeddb://browser-phish-model';
const EXT_MODEL_URL = chrome.runtime.getURL('tfjs_model/model.json');
const EXT_NORM_URL = chrome.runtime.getURL('tfjs_model/normalization.json');

let model = null;
let normBounds = null;
let initPromise = null;

//trying to use config to keep varibles that may need to be modified
// easy to access
const CONFIG = {
  THRESHOLD: 0.5
};

//Build out the model loading at this point
async function ensureModelLoaded() {
  if (model && normBounds) return;
  if (!initPromise) {
    initPromise = (async () => {
      try {
        // Hit the indexed version first
        try {
          model = await tf.loadLayersModel(IDB_MODEL_URL);
          console.log("BrowserPhish: Loaded from cache.");
        } catch (cacheMiss) {
          // on fail load from extension and then cache it
          model = await tf.loadLayersModel(EXT_MODEL_URL);
          await model.save(IDB_MODEL_URL);
          console.log("BrowserPhish: Loaded model from bundle and cached to IndexedDB.");
        }

        //Load normalization bounds from chrome.storage.local or fetch from bundle
        const stored = await chrome.storage.local.get(['normBounds']);
        if (stored && stored.normBounds) {
          normBounds = stored.normBounds;
        } else {
          const normRes = await fetch(EXT_NORM_URL);
          normBounds = await normRes.json();
          await chrome.storage.local.set({ normBounds });
        }
        tf.tidy(() => {
          model.predict(tf.zeros([1, 8])).dataSync();
        });
      } catch (err) {
        // Reset so subsequent messages can retry
        initPromise = null;
        console.error("BrowserPhish: Initialization error:", err);
      }
    })();
  }
  return initPromise;
}

// Again from peer feedback utilizing chrome alarams, 
// currently checking every minute
// will need to be tested once mounted to hone in on
// the actual time to revist
chrome.runtime.onInstalled.addListener(() => {
  ensureModelLoaded();
  chrome.alarms.create('modelHealthCheck', { periodInMinutes: 1 });
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === 'modelHealthCheck') {
    ensureModelLoaded();
  }
});

// Warm up worker on startup
ensureModelLoaded();

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.type === 'ANALYZE_DOM') {
    ensureModelLoaded().then(() => {
      if (!model || !normBounds) {
        sendResponse({ status: 'error', message: 'Model initialization failed' });
        return;
      }

      //debugging data point for tracking
      const latTimeStart = performance.now();
      // get the features returned from the page
      const rawFeatures = request.features;
      // normalize them
      const normalized = rawFeatures.map((val, i) =>
        (val - normBounds.min[i]) / ((normBounds.max[i] - normBounds.min[i]) || 1)
      );

      //generate msg along with debug data
      tf.tidy(() => {
        const inputTensor = tf.tensor2d([normalized]);
        const score = model.predict(inputTensor).dataSync()[0];
        const latTimeEnd = performance.now();
        const infLatTime = latTimeEnd - latTimeStart;
        const isPhishing = score >= CONFIG.THRESHOLD;

        // ADD THIS BLOCK: Visual UI badge indicator per tab
        if (sender.tab && sender.tab.id) {
          chrome.action.setBadgeText({
            text: isPhishing ? 'PHISH' : 'SAFE',
            tabId: sender.tab.id
          });
          chrome.action.setBadgeBackgroundColor({
            color: isPhishing ? '#D32F2F' : '#2E7D32',
            tabId: sender.tab.id
          });
        }

        console.log(
          `URL: ${sender.tab ? sender.tab.url : 'unknown'} | ` +
          `Score: ${score.toFixed(4)} | Phish: ${isPhishing} | ` +
          `Inference: ${infLatTime.toFixed(4)} ms`
        );
        sendResponse({
          status: 'ok',
          isPhishing,
          score,
          infLatTime
        });
      });
    });
    return true; // Keep message channel open for async sendResponse
  }
});