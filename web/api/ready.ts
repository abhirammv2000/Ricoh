import { wakeUp } from "../lib/proxy.js";

export async function GET(): Promise<Response> {
  return wakeUp({ apiUrl: process.env.CITERA_API_URL });
}
