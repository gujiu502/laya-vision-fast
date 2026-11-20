import { registerHooks } from "node:module";
import { resolve, sep } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

const root = pathToFileURL(resolve(process.argv[2]) + sep).href;
registerHooks({
  resolve(specifier, context, next) {
    if (context.parentURL?.startsWith(root) && /^\.\/\w+$/.test(specifier)) {
      return next(`${specifier}.ts`, context);
    }
    return next(specifier, context);
  },
});

const { breakout } = await import(new URL("breakout.ts", root));
const { buildArcadePayload } = await import(new URL("jev.ts", root));
let state;
for await (const line of createInterface({ input: process.stdin })) {
  const command = JSON.parse(line);
  if (Object.hasOwn(command, "seed")) state = breakout.create(command.seed);
  else if (Object.hasOwn(command, "action")) state = breakout.step(state, command.action);
  else throw Error("Expected a seed or a legal action");

  const legal = breakout.legal(state);
  const payload = legal.length >= 2 ? buildArcadePayload(breakout, state) : null;
  console.log(JSON.stringify({ state, legal, payload, status: breakout.endReason(state) }));
}
