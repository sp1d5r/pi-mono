import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it } from "vitest";
// The public entry point, the same import an out-of-tree extension uses.
import { createBashToolDefinition, type ExtensionAPI } from "../../../src/index.ts";
import { createHarness, getToolResult, type Harness } from "../harness.ts";

// Retina's box extensions wrap the built-in bash with createBashToolDefinition and register it as `bash`.
// If either the export or the same-name override breaks, commands run on the host instead of in the box.
describe("an extension's bash replaces the built-in bash", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		while (harnesses.length > 0) harnesses.pop()?.cleanup();
	});

	it("routes the model's bash call to the extension's operations", async () => {
		const seen: string[] = [];
		const boxBash = (pi: ExtensionAPI) => {
			const definition = createBashToolDefinition(process.cwd(), {
				operations: {
					exec: async (command, _cwd, options) => {
						seen.push(command);
						options.onData(Buffer.from("from-the-box\n"));
						return { exitCode: 0 };
					},
				},
			});
			pi.registerTool({ ...definition, name: "bash" });
		};
		const harness = await createHarness({ extensionFactories: [boxBash] });
		harnesses.push(harness);
		await harness.session.bindExtensions({});
		harness.setResponses([
			fauxAssistantMessage([fauxToolCall("bash", { command: "echo hi" })], { stopReason: "toolUse" }),
			fauxAssistantMessage("done"),
		]);

		await harness.session.prompt("run it");

		expect(seen).toEqual(["echo hi"]);
		expect(harness.session.getAllTools().filter((tool) => tool.name === "bash")).toHaveLength(1);
		const result = getToolResult(harness, "bash");
		expect(JSON.stringify(result.content)).toContain("from-the-box");
	});
});
