import { WEIGHTS } from "./weigths";

function dense(x: number[], W: number[][], b: number[]) {
  const output = new Array(b.length).fill(0);
  for (let i = 0; i < b.length; i++) {
    for (let j = 0; j < x.length; j++) {
      output[i] += x[j] * W[i][j];
    }
    output[i] += b[i];
  }
  return output;
}

function relu(x: number[]) {
  return x.map(v => Math.max(0, v));
}

function softmax(x: number[]) {
  const e = x.map(v => Math.exp(v - Math.max(...x)));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / sum);
}

export function predict(input: number[], applySoftmax = true) {
  if (input.length !== WEIGHTS.input_size) {
    throw new Error(`Input must be length ${WEIGHTS.input_size}`);
  }
  // Layer 1
  let x = dense(input, WEIGHTS.fc1_weight, WEIGHTS.fc1_bias);
  x = relu(x);
  // Layer 2
  x = dense(x, WEIGHTS.fc2_weight, WEIGHTS.fc2_bias);
  x = relu(x);
  // Layer 3
  x = dense(x, WEIGHTS.fc3_weight, WEIGHTS.fc3_bias);
  x = relu(x);
  // Layer 4
  x = dense(x, WEIGHTS.fc4_weight, WEIGHTS.fc4_bias);
  // Optional softmax
  return applySoftmax ? softmax(x) : x;
}
