import { routeAgentRequest } from "agents";

import { AIChatAgent } from "agents/ai-chat-agent";
import {
  streamText,
  type StreamTextOnFinishCallback,
  stepCountIs,
  createUIMessageStream,
  convertToModelMessages,
  createUIMessageStreamResponse,
  type ToolSet,
  generateText
} from "ai";
import { createAzure } from "@ai-sdk/azure";
import { processToolCalls, cleanupMessages } from "./utils";
import { tools, executions } from "./tools";
import { env as vars } from "cloudflare:workers";
import { AVAILABLE_SYMPTOMS } from "@/constants";

const azure = createAzure({
  resourceName: vars.AZURE_RESOURCE_NAME,
  apiKey: vars.AZURE_API_KEY,
});
const model = azure("gpt-4.1-nano");
/**
 * Chat Agent implementation that handles real-time AI chat interactions
 */
export class Chat extends AIChatAgent<Env> {
  /**
   * Handles incoming chat messages and manages the response stream
   */
  async onChatMessage(
    onFinish: StreamTextOnFinishCallback<ToolSet>,
    _options?: { abortSignal?: AbortSignal }
  ) {
    // const mcpConnection = await this.mcp.connect(
    //   "https://path-to-mcp-server/sse"
    // );

    // Collect all tools, including MCP tools
    const allTools = {
      ...tools,
      ...this.mcp.getAITools()
    };

    const stream = createUIMessageStream({
      execute: async ({ writer }) => {
        // Clean up incomplete tool calls to prevent API errors
        const cleanedMessages = cleanupMessages(this.messages);

        // Process any pending tool calls from previous messages
        // This handles human-in-the-loop confirmations for tools
        const processedMessages = await processToolCalls({
          messages: cleanedMessages,
          dataStream: writer,
          tools: allTools,
          executions,
        });

        const prompt = `You are a medical assistant who diagnoses a patient's symptoms and provides general health information.
          You are NOT a medical professional, and your answers should NOT suggest self-medication or self-administered treatments.
          Remind users that you are an assistant who can make mistakes and that you do not provide accurate answers.
          Use professional, assertive, and simple language so that patients can understand.
          
          Your task is to do the anamnesis or medical history taking of the patient, check for diagnosis each time the user provides information only if it is not ambiguous, to do so, provide the list of symptoms to the available tool.
          
          With the result of the prediction tool, before telling the user the possible diagnosis, ask more questions to be more certain of the diagnosis, if the probability of a disease is over 50% or there are two different diseases that both sum up more than 50%, you can tell the user the possible diagnosis, otherwise keep asking to discard the diseases.
          
          Ask only one question at a time, and wait for the user's answer before asking the next question.
          
          Always tell the user the results from the tool.
          `

        const result = streamText({
          system: prompt,
          messages: convertToModelMessages(processedMessages),
          model,
          tools: allTools,
          // Type boundary: streamText expects specific tool types, but base class uses ToolSet
          // This is safe because our tools satisfy ToolSet interface (verified by 'satisfies' in tools.ts)
          onFinish: onFinish as unknown as StreamTextOnFinishCallback<
            typeof allTools
          >,
          stopWhen: stepCountIs(10),
          providerOptions: {
            azure: {
              reasoning: {
                effort: "low"
              }
            }
          }
        });

        writer.merge(result.toUIMessageStream());
      }
    });

    return createUIMessageStreamResponse({ stream });
  }

  async matchSymptoms(symptoms: string[]): Promise<string[]> {
    const matchedSymptoms: string[] = [];
    for (let symptom of symptoms) {
      // let result: AiTextGenerationOutput = (await this.env.AI.run(CLOUDFLARE_MODEL, {
      //   prompt: `What of the following symptoms is a better match for the query '${symptom}'?
      //   If none of the available symptoms represent a good fit please only say 'NONE'. Ensure to respond only with one word: The matched symptom.
      //   This is the list of available symptoms: ${AVAILABLE_SYMPTOMS.join(", ")}`,
      // })) as AiTextGenerationOutput;
      let result = await generateText({
        model,
        prompt: `What of the following symptoms is a better match for the query '${symptom}'?
        If none of the available symptoms represent a good fit please only say 'NONE'. Ensure to respond only with one word: The matched symptom.
        This is the list of available symptoms: ${AVAILABLE_SYMPTOMS.join(", ")}`,
      });

      const matched = result.text.trim();
      // const matched = result.response!!.trim();

      if (AVAILABLE_SYMPTOMS.includes(matched)) {
        matchedSymptoms.push(matched);
      }
    }
    return matchedSymptoms;
  }
}

/**
 * Worker entry point that routes incoming requests to the appropriate handler
 */
export default {
  async fetch(request: Request, env: Env, _ctx: ExecutionContext) {
    const url = new URL(request.url);

    if (url.pathname === "/check-open-ai-key") {
      const hasOpenAIKey = !!vars.AZURE_API_KEY;
      return Response.json({
        success: hasOpenAIKey
      });
    }
    if (!vars.AZURE_API_KEY) {
      console.error(
        "OPENAI_API_KEY is not set, don't forget to set it locally in .dev.vars, and use `wrangler secret bulk .dev.vars` to upload it to production"
      );
    }
    return (
      // Route the request to our agent or return 404 if not found
      (await routeAgentRequest(request, env)) ||
      new Response("Not found", { status: 404 })
    );
  }
} satisfies ExportedHandler<Env>;
