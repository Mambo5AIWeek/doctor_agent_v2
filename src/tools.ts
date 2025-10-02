/**
 * Tool definitions for the AI chat agent
 * Tools can either require human confirmation or execute automatically
 */
import { tool, type ToolSet } from "ai";
import { z } from "zod/v3";

import type { Chat } from "./server";
import { getCurrentAgent } from "agents";
import { AVAILABLE_DISEASES, AVAILABLE_SYMPTOMS } from "@/constants";
import { predict } from "@/inference";

/**
 * Weather information tool that requires human confirmation
 * When invoked, this will present a confirmation dialog to the user
 */

/**
 * Local time tool that executes automatically
 * Since it includes an execute function, it will run without user confirmation
 * This is suitable for low-risk operations that don't need oversight
 */
const getProbabilities = (symptoms: string[]) => {
  const x = [];

  for (let symptom of AVAILABLE_SYMPTOMS) {
    if (symptoms.includes(symptom)) {
      x.push(1);
    } else {
      x.push(0);
    }
  }

  const prediction_result = predict(x);
  const diseases: {disease: string, probability: number}[] = [];

  for (let i = 0; i < prediction_result.length; i++) {
    diseases.push({disease: AVAILABLE_DISEASES[i], probability: prediction_result[i]})
  }

  diseases.sort((a, b) => b.probability - a.probability);

  return diseases.slice(0, 5);
}


const getDiagnosis = tool({
  description: "get the probabilities for each deseases given a list of symptoms",
  inputSchema: z.object({symptoms: z.array(z.string())}),
  execute: async ({ symptoms }): Promise<string> => {
    const { agent } = getCurrentAgent<Chat>();
    const matchedSymptoms = await agent!.matchSymptoms(symptoms);

    console.log(`Given the input ${symptoms}, the matched symptoms are: ${matchedSymptoms.toString()}`)

    if (matchedSymptoms.length == 0) {
      return "ERROR: None of the provided symptoms are available for analysis. Do further inquiry."
    }

    const result = getProbabilities(matchedSymptoms);
    console.log("The predicted results are:", result);
    return JSON.stringify(result);
  }
});

/**
 * Export all available tools
 * These will be provided to the AI model to describe available capabilities
 */
export const tools = {
  getDiagnosis,
} satisfies ToolSet;

/**
 * Implementation of confirmation-required tools
 * This object contains the actual logic for tools that need human approval
 * Each function here corresponds to a tool above that doesn't have an execute function
 */
export const executions = {
};
