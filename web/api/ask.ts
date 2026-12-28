import { forwardQuestion, keysFrom } from "../lib/proxy.js";

export async function POST(request: Request): Promise<Response> {
  return forwardQuestion(request, { apiUrl: process.env.CITERA_API_URL, apiKeys: keysFrom(process.env) });
}
