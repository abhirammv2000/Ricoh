import { forwardQuestion } from "../lib/proxy.js";

export async function POST(request: Request): Promise<Response> {
  return forwardQuestion(request, { apiUrl: process.env.CITERA_API_URL, apiKey: process.env.CITERA_API_KEY });
}
