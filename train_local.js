const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');
const path = require('path');

const CONFIG = {
  DATA_PATH: './dataset.json',
  EXPORT_DIR: './tfjs_model',
  CSV_PATH: './training_history.csv',
  EPOCHS: 50,
  VAL_SPLT: 0.2,
  TEST_SPLIT: 0.0, // Development evaluation split within dataset.json
  HN_LAY_1: 64,
  HN_LAY_2: 32,
  HN_LAY_3: 16
};

// computes bounds for later eval
function computeNormalizationBounds(inputs) {
  const numFeatures = inputs[0].length;
  const min = new Array(numFeatures).fill(Infinity);
  const max = new Array(numFeatures).fill(-Infinity);
  
  for (const row of inputs) {
    for (let i = 0; i < numFeatures; i++) {
      if (row[i] < min[i]) min[i] = row[i];
      if (row[i] > max[i]) max[i] = row[i];
    }
  }
  
  return { min, max };
}

// Normalizes a vector
function normalizeVector(row, min, max) {
  return row.map((val, i) => (val - min[i]) / ((max[i] - min[i]) || 1));
}

// Trains the model across 50 epoch as defined in config
async function trainAndSaveModel() {
  console.log(`Loading dataset from ${CONFIG.DATA_PATH}`);
  if (!fs.existsSync(CONFIG.DATA_PATH)) {
    throw new Error(`Dataset not found at ${CONFIG.DATA_PATH}.`);
  }

  // data already split in batch_process into train/test and eval
  let rawData = JSON.parse(fs.readFileSync(CONFIG.DATA_PATH, 'utf8'));

  // need to configure testing data splits
  const devTestSize = Math.floor(rawData.length * CONFIG.TEST_SPLIT);
  const trainValData = rawData.slice(0, rawData.length - devTestSize);

  // handle data input
  const rawInputs = trainValData.map(d => d.input);
  const labels = trainValData.map(d => d.label);
  const numFeatures = rawInputs[0].length;

  console.log(`Computing normalization bounds on ${trainValData.length} training/validation samples`);
  const { min, max } = computeNormalizationBounds(rawInputs);
  const normalizedInputs = rawInputs.map(row => normalizeVector(row, min, max));

  const inputTensor = tf.tensor2d(normalizedInputs);
  const labelTensor = tf.tensor2d(labels, [labels.length, 1]);

  // cleaned up model building layout and removed old testing mehtods
  console.log(`Building FFNN with (${CONFIG.HN_LAY_1} -> ${CONFIG.HN_LAY_2} -> ${CONFIG.HN_LAY_3} -> 1)`);
  const model = tf.sequential();
  
  model.add(tf.layers.dense({ units: CONFIG.HN_LAY_1, inputShape: [numFeatures], activation: 'relu' }));
  model.add(tf.layers.batchNormalization());
  
  model.add(tf.layers.dense({ units: CONFIG.HN_LAY_2, activation: 'relu' }));
  model.add(tf.layers.batchNormalization());
  
  model.add(tf.layers.dense({ units: CONFIG.HN_LAY_3, activation: 'relu' }));
  model.add(tf.layers.batchNormalization());
  
  model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

  model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });

  // CSV headers for Excel
  const csvRows = ['Epoch,Train_Loss,Train_Acc_Pct,Val_Loss,Val_Acc_Pct'];

  console.log(`Training model for ${CONFIG.EPOCHS} epochs`);
  await model.fit(inputTensor, labelTensor, {
    epochs: CONFIG.EPOCHS,
    validationSplit: CONFIG.VAL_SPLT,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        const trainAcc = (logs.acc !== undefined ? logs.acc : logs.accuracy);
        const valAcc = (logs.val_acc !== undefined ? logs.val_acc : logs.val_accuracy);
        const trainAccPct = (trainAcc * 100).toFixed(2);
        const valAccPct = (valAcc * 100).toFixed(2);
        csvRows.push(`${epoch + 1},${logs.loss.toFixed(4)},${trainAccPct},${logs.val_loss.toFixed(4)},${valAccPct}`);
        if ((epoch + 1) % 10 === 0 || epoch === 0) {
          console.log(`   Epoch ${epoch + 1}/${CONFIG.EPOCHS}: loss = ${logs.loss.toFixed(4)}, val_acc = ${valAcc.toFixed(4)}`);
        }
      }
    }
  });

  // Ensure export directory exists
  if (!fs.existsSync(CONFIG.EXPORT_DIR)) {
    fs.mkdirSync(CONFIG.EXPORT_DIR, { recursive: true });
  }

  console.log(`Writing out model, metadata, and CSV metrics.`);
  await model.save(`file://${CONFIG.EXPORT_DIR}`);
  fs.writeFileSync(
    path.join(CONFIG.EXPORT_DIR, 'normalization.json'),
    JSON.stringify({ min, max }, null, 2)
  );
  fs.writeFileSync(CONFIG.CSV_PATH, csvRows.join('\n'), 'utf8');

  // Clean up tensors from memory
  inputTensor.dispose();
  labelTensor.dispose();
  console.log(`Success! Model exported to ${CONFIG.EXPORT_DIR}/ and metrics saved to ${CONFIG.CSV_PATH}.`);
}

trainAndSaveModel();