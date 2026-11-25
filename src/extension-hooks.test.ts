/**
 * Drives the extension through its registered hooks and tools with a stub
 * ExtensionAPI, so behaviour is checked end-to-end rather than per helper.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";

// pi-memory reads ~/.pi/agent/settings.json; point HOME at an empty dir so a
// developer's real config (e.g. a live embedding provider) cannot leak in.
// node --test runs each file in its own process, so this stays local.
const fakeHome = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memory-home-"));
process.env.HOME = fakeHome;
process.env.USERPROFILE = fakeHome;
const { default: piMemory } = await import("./index.js");

type Api = Parameters<typeof piMemory>[0];
type Handler = (event: unknown, ctx: unknown) => unknown;
type Tool = { execute: (...args: unknown[]) => Promise<{ content: { text: string }[] }> };

function createHarness(
  memorySettings: Record<string, unknown>,
  finish?: () => unknown,
  execResult?: { code: number; stdout?: string; stderr?: string },
) {
  const project = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memory-hooks-"));
  fs.mkdirSync(path.join(project, ".pi"), { recursive: true });
  fs.writeFileSync(
    path.join(project, ".pi", "settings.json"),
    JSON.stringify({ "pi-memory": { localPath: path.join(project, "memory") }, memory: memorySettings }),
  );

  const handlers = new Map<string, Handler>();
  const tools = new Map<string, Tool>();
  const notifications: { text: string; level?: string }[] = [];
  const statuses: string[] = [];
  const sent: { customType?: string; content?: string }[] = [];
  const execCalls: unknown[][] = [];
  const pi = {
    on: (name: string, h: Handler) => void handlers.set(name, h),
    registerTool: (t: Tool & { name: string }) => void tools.set(t.name, t),
    registerCommand() {},
    sendMessage: (m: { customType?: string; content?: string }) => void sent.push(m),
    exec: async (...args: unknown[]) => {
      execCalls.push(args);
      return execResult ?? { code: 0, stdout: JSON.stringify(finish?.() ?? { semantic: [], lessons: [] }) };
    },
  };
  piMemory(pi as unknown as Api);

  const ctx = {
    cwd: project,
    model: { provider: "fixture", id: "approved" },
    // Access-check stub: the session model is callable, the configured
    // consolidation model is not unless a test says otherwise.
    modelRegistry: {
      find: (provider: string, id: string) => ({ provider, id }),
      hasConfiguredAuth: (_model: unknown) => false,
    },
    hasUI: true,
    ui: {
      setStatus: (_key: string, value: string) => void statuses.push(value),
      notify: (text: string, level?: string) => void notifications.push({ text, level }),
    },
    sessionManager: { getBranch: () => [], getEntries: () => [] },
  };

  const call = async (tool: string, params: Record<string, unknown>) =>
    (await tools.get(tool)!.execute("id", params, undefined, undefined, ctx)).content[0]!.text;

  return {
    ctx,
    handlers,
    notifications,
    statuses,
    sent,
    execCalls,
    call,
    async cleanup() {
      await handlers.get("session_shutdown")?.({}, ctx);
      fs.rmSync(project, { recursive: true, force: true });
    },
  };
}

async function withoutEnv<T>(name: string, fn: () => Promise<T>): Promise<T> {
  const saved = process.env[name];
  delete process.env[name];
  try {
    return await fn();
  } finally {
    if (saved !== undefined) process.env[name] = saved;
  }
}

describe("memory startup under contention", () => {
  it("opens an existing WAL database after another connection releases its lock", async () => {
    await withoutEnv("PI_MEMORY_LOCAL_PATH", async () => {
      const h = createHarness({});
      const dir = path.join(h.ctx.cwd, "memory");
      fs.mkdirSync(dir);
      const holder = new DatabaseSync(path.join(dir, "memory.db"));
      try {
        holder.exec("PRAGMA journal_mode = WAL; PRAGMA locking_mode = EXCLUSIVE; BEGIN EXCLUSIVE; CREATE TABLE lock_fixture (id)");
        await Promise.all([
          h.handlers.get("session_start")!({}, h.ctx),
          delay(150).then(() => {
            holder.exec("COMMIT");
            holder.close();
          }),
        ]);
        assert.deepEqual(h.notifications, []);
        assert.match(await h.call("memory_remember", { type: "fact", key: "fixture.startup", value: "contention resolved" }), /fixture\.startup/);
        assert.match(await h.call("memory_search", { query: "contention resolved" }), /fixture\.startup/);
      } finally {
        if (holder.isOpen) holder.close();
        await h.cleanup();
      }
    });
  });
});

describe("account-scoped automatic project learning", () => {
  it("recalls SGLNEW from a task tree, writes fresh project memory, and creates and updates a private skill", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-web-project-learning-"));
    const account = path.join(root, "developer-a");
    const other = path.join(root, "developer-b");
    const worktree = path.join(root, "pi-worktrees", "sglnew", "sess-probe");
    for (const dir of [account, other, worktree]) fs.mkdirSync(dir, { recursive: true });
    fs.writeFileSync(path.join(account, "auto-learn-project"), "sglnew\n");
    let version = 1;
    const h = createHarness({}, () => ({
      semantic: [{ key: "project.sglnew.verification", value: "stock smoke validation", confidence: 0.99 }],
      lessons: [{ rule: "Validate inventory adjustments against a clean stock snapshot", category: "inventory", negative: false }],
      skill: {
        name: "stock-verification", description: "Use for checking inventory adjustments",
        body: `# Workflow\n\n1. Start from an isolated stock fixture.\n2. Compare quantities after the adjustment.\n3. Verify expected totals against case ${version}.`,
        evidence: "The fixture completed and all expected stock totals matched.",
      },
    }));
    const originalCwd = h.ctx.cwd;
    const previous = process.env.PI_MEMORY_LOCAL_PATH;
    process.env.PI_MEMORY_LOCAL_PATH = account;
    const complete = async () => {
      await h.handlers.get("agent_end")!({ messages: [
        { role: "user", content: "Check inventory adjustments" },
        ...Array.from({ length: 5 }, () => ({ role: "toolResult" })),
        { role: "assistant", stopReason: "stop", content: "Verified stock totals with the isolated fixture" },
      ] }, h.ctx);
    };
    try {
      h.ctx.cwd = worktree;
      await h.handlers.get("session_start")!({}, h.ctx);
      await complete();
      assert.ok((h.execCalls[0]![1] as string[]).includes("fixture/approved"));
      await h.handlers.get("before_agent_start")!({ prompt: "stock smoke validation" }, h.ctx);
      const ctx = await h.handlers.get("context")!({ messages: [{ role: "user", content: "stock?" }] }, h.ctx) as { messages: {content: string}[] };
      assert.match(ctx.messages[0]!.content, /stock smoke validation/);
      const first = await h.handlers.get("resources_discover")!({}, h.ctx) as { skillPaths: string[] };
      assert.equal(first.skillPaths.length, 1);
      assert.ok(first.skillPaths[0]!.startsWith(fs.realpathSync(account) + path.sep));
      version++;
      await complete();
      assert.match(fs.readFileSync(first.skillPaths[0]!, "utf8"), /case 2\./);
      assert.deepEqual(fs.readdirSync(other), []);
    } finally {
      h.ctx.cwd = originalCwd;
      await h.cleanup();
      if (previous === undefined) delete process.env.PI_MEMORY_LOCAL_PATH;
      else process.env.PI_MEMORY_LOCAL_PATH = previous;
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("automatic project skills for account-scoped stores", () => {
  it("creates and then upgrades a skill for the session's Git repository without a marker", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memory-skill-"));
    const repo = path.join(root, "sample-repo");
    const account = path.join(root, "account");
    fs.mkdirSync(path.join(repo, ".git"), { recursive: true });
    fs.mkdirSync(account, { recursive: true });
    let version = 1;
    const h = createHarness({}, () => ({
      semantic: [{ key: "project.sample-repo.verify", value: "check with make test", confidence: 0.9 }],
      lessons: [{ rule: "Run the fixture before claiming success", category: "testing", negative: false }],
      skill: {
        name: "fixture-check",
        description: "Use when verifying the fixture workflow",
        body: `# Workflow\n\n1. Build the fixture.\n2. Run it.\n3. Version ${version}.`,
        evidence: "The fixture ran and produced the expected output.",
      },
    }));
    const previous = process.env.PI_MEMORY_LOCAL_PATH;
    process.env.PI_MEMORY_LOCAL_PATH = account;
    const originalCwd = h.ctx.cwd;
    const complete = () =>
      h.handlers.get("agent_end")!(
        {
          messages: ["verify the fixture", "did it pass", "remember this workflow"].flatMap((q) => [
            { role: "user", content: q },
            { role: "assistant", content: "built and ran it" },
          ]),
        },
        h.ctx,
      );
    try {
      h.ctx.cwd = repo;
      await h.handlers.get("session_start")!({}, h.ctx);
      await complete();
      await h.handlers.get("session_before_switch")!({}, h.ctx);

      const prompt = (h.execCalls[0]![1] as string[]).join("\n");
      assert.match(prompt, /Project skill/);
      assert.match(prompt, /sample-repo/);

      const first = (await h.handlers.get("resources_discover")!({}, h.ctx)) as { skillPaths: string[] };
      assert.equal(first.skillPaths.length, 1);
      const skillPath = first.skillPaths[0]!;
      assert.ok(skillPath.endsWith(path.join("sample-repo", "fixture-check", "SKILL.md")));
      assert.match(fs.readFileSync(skillPath, "utf8"), /Version 1\./);

      version = 2;
      await complete();
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      const secondPrompt = (h.execCalls[1]![1] as string[]).join("\n");
      assert.match(secondPrompt, /fixture-check/, "upgrade prompt must list the existing skill");
      assert.match(fs.readFileSync(skillPath, "utf8"), /Version 2\./);
      assert.match(fs.readFileSync(skillPath, "utf8"), /pi-memory-version: "2"/);
    } finally {
      h.ctx.cwd = originalCwd;
      if (previous === undefined) delete process.env.PI_MEMORY_LOCAL_PATH;
      else process.env.PI_MEMORY_LOCAL_PATH = previous;
      await h.cleanup();
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("does not capture skills outside a Git checkout", async () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "pi-memory-nogit-"));
    const account = path.join(root, "account");
    fs.mkdirSync(account, { recursive: true });
    const h = createHarness({}, () => ({
      semantic: [],
      lessons: [],
      skill: {
        name: "should-not-exist",
        description: "Use when the directory is not a repository",
        body: "# Workflow\n\n1. This should never be written because there is no Git repository.",
        evidence: "No repository was present in the working directory at all.",
      },
    }));
    const previous = process.env.PI_MEMORY_LOCAL_PATH;
    process.env.PI_MEMORY_LOCAL_PATH = account;
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(
        {
          messages: ["one", "two", "three"].flatMap((q) => [
            { role: "user", content: q },
            { role: "assistant", content: "ok" },
          ]),
        },
        h.ctx,
      );
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok(!(h.execCalls[0]![1] as string[]).join("\n").includes("Project skill"));
      assert.deepEqual(fs.readdirSync(account).filter((name) => name === "skills"), []);
    } finally {
      if (previous === undefined) delete process.env.PI_MEMORY_LOCAL_PATH;
      else process.env.PI_MEMORY_LOCAL_PATH = previous;
      await h.cleanup();
      fs.rmSync(root, { recursive: true, force: true });
    }
  });
});

describe("embedding failures are surfaced, not silent (#30)", () => {
  it("notifies once with cause and fix, and keyword search keeps working", async () => {
    await withoutEnv("OPENAI_API_KEY", async () => {
      const h = createHarness({ embedding: { type: "openai" } });
      try {
        await h.handlers.get("session_start")!({}, h.ctx);

        assert.equal(h.notifications.length, 1);
        const [note] = h.notifications;
        assert.equal(note!.level, "warning");
        assert.match(note!.text, /semantic search unavailable: no API key is configured for openai embeddings/);
        assert.match(note!.text, /OPENAI_API_KEY/);
        assert.match(note!.text, /Keyword search still works/);

        await h.call("memory_remember", { type: "fact", key: "pref.editor", value: "nvim with lazy.nvim" });
        assert.match(await h.call("memory_search", { query: "editor" }), /pref\.editor: nvim with lazy\.nvim/);
        assert.match(await h.call("memory_stats", {}), /Semantic search is failing: no API key/);
        assert.equal(h.notifications.length, 1, "same cause must not be re-notified");
      } finally {
        await h.cleanup();
      }
    });
  });

  it("reports a provider that fails at query time and still returns lexical hits", async () => {
    // Loopback port 9 refuses connections immediately; no network needed.
    const h = createHarness({ embedding: { type: "ollama", url: "http://127.0.0.1:9" } });
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      assert.equal(h.notifications.length, 0, "nothing to embed yet, nothing to report");

      await h.call("memory_remember", { type: "fact", key: "tool.jq.usage", value: "prefer jq over python for JSON" });
      assert.match(await h.call("memory_search", { query: "jq" }), /tool\.jq\.usage/);

      assert.equal(h.notifications.length, 1);
      assert.match(h.notifications[0]!.text, /Ollama is not reachable at http:\/\/127\.0\.0\.1:9/);
      assert.match(h.notifications[0]!.text, /ollama serve/);
    } finally {
      await h.cleanup();
    }
  });
});

describe("per-turn injection through the hooks", () => {
  const conversation = [
    { role: "user", content: "earlier question" },
    { role: "assistant", content: [{ type: "text", text: "earlier answer" }] },
    { role: "user", content: "which editor do I use?" },
    { role: "assistant", content: [{ type: "toolCall", id: "t1", name: "read", arguments: {} }] },
    { role: "toolResult", toolCallId: "t1", content: [{ type: "text", text: "file" }] },
  ];

  async function seeded(memorySettings: Record<string, unknown>) {
    const h = createHarness(memorySettings);
    await h.handlers.get("session_start")!({}, h.ctx);
    await h.call("memory_remember", { type: "fact", key: "pref.editor", value: "neovim editor with lazy.nvim" });
    return h;
  }

  it("context-hook (default): leaves the system prompt alone and splices memory before the latest user turn", async () => {
    const h = await seeded({});
    try {
      const start = await h.handlers.get("before_agent_start")!(
        { prompt: "which editor do I use?", systemPrompt: "SYS" },
        h.ctx,
      );
      assert.equal(start, undefined, "system prompt must not be modified");

      const messages = conversation.map((m) => ({ ...m }));
      // Called on every LLM call in the turn, including tool-call continuations.
      for (let call = 0; call < 2; call++) {
        const out = (await h.handlers.get("context")!({ messages }, h.ctx)) as { messages: any[] };
        assert.equal(out.messages.length, conversation.length + 1);
        assert.equal(out.messages[2].role, "user");
        assert.match(out.messages[2].content, /^<memory>/);
        assert.match(out.messages[2].content, /editor: neovim editor with lazy\.nvim/);
        assert.equal(out.messages[3].content, "which editor do I use?", "user question stays the last user turn");
        assert.equal(out.messages.at(-1).role, "toolResult");
      }
      assert.equal(messages.length, conversation.length, "event.messages is not mutated");
    } finally {
      await h.cleanup();
    }
  });

  it("context-hook: injects nothing when no memory matches", async () => {
    const h = createHarness({});
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("before_agent_start")!({ prompt: "unrelated", systemPrompt: "SYS" }, h.ctx);
      assert.equal(await h.handlers.get("context")!({ messages: conversation }, h.ctx), undefined);
    } finally {
      await h.cleanup();
    }
  });

  it("system-prompt mode appends to the system prompt and skips the context hook", async () => {
    const h = await seeded({ injectionMode: "system-prompt" });
    try {
      const start = (await h.handlers.get("before_agent_start")!(
        { prompt: "which editor do I use?", systemPrompt: "SYS" },
        h.ctx,
      )) as { systemPrompt: string };
      assert.match(start.systemPrompt, /^SYS\n\n<memory>/);
      assert.match(start.systemPrompt, /editor: neovim editor with lazy\.nvim/);
      assert.equal(await h.handlers.get("context")!({ messages: conversation }, h.ctx), undefined);
    } finally {
      await h.cleanup();
    }
  });

  it("perTurnInjection: false injects once at session_start instead", async (t) => {
    // session_start with a non-empty store arms a 5s status-clear timer.
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const h = createHarness({ perTurnInjection: false });
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.call("memory_remember", { type: "fact", key: "pref.editor", value: "neovim editor" });
      // A later session over the same store gets the one-shot dump.
      await h.handlers.get("session_start")!({}, h.ctx);
      assert.equal(h.sent.filter((m) => m.customType === "pi-memory-context").length, 1);
      assert.equal(
        await h.handlers.get("before_agent_start")!({ prompt: "editor", systemPrompt: "SYS" }, h.ctx),
        undefined,
      );
      assert.equal(await h.handlers.get("context")!({ messages: conversation }, h.ctx), undefined);
    } finally {
      await h.cleanup();
    }
  });
});

describe("consolidation status", () => {
  const threeTurns = {
    messages: ["one", "two", "three"].flatMap((n) => [
      { role: "user", content: `remember preference ${n}` },
      { role: "assistant", content: "ok" },
    ]),
  };

  it("session_before_switch consolidates and always clears the status", async () => {
    const h = createHarness({ consolidationModel: "test/model" });
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.deepEqual(h.statuses.slice(-2), ["🧠 Consolidating memory...", ""]);
      assert.equal(h.execCalls.length, 1);

      // Queue was reset, so shutdown has nothing left to consolidate.
      await h.handlers.get("session_shutdown")!({}, h.ctx);
      assert.equal(h.execCalls.length, 1);
    } finally {
      await h.cleanup();
    }
  });

  it("uses the session model when the configured model is not available to this account", async () => {
    // pi-web-ui renders the operator's consolidation model into every account,
    // but a sub-account may not have that provider. Extraction must still run.
    const h = createHarness({ consolidationModel: "operator-only/model" });
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.equal(h.execCalls.length, 1);
      assert.ok((h.execCalls[0]![1] as string[]).includes("fixture/approved"));
      assert.ok(!(h.execCalls[0]![1] as string[]).includes("operator-only/model"));
    } finally {
      await h.cleanup();
    }
  });

  it("keeps the configured model when the account can actually call it", async () => {
    const h = createHarness({ consolidationModel: "test/model" });
    h.ctx.modelRegistry.hasConfiguredAuth = () => true;
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok((h.execCalls[0]![1] as string[]).includes("test/model"));
    } finally {
      await h.cleanup();
    }
  });

  it("uses the configured model when the session has not reported one", async () => {
    const h = createHarness({ consolidationModel: "test/model" });
    (h.ctx as { model?: unknown }).model = undefined;
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok((h.execCalls[0]![1] as string[]).includes("test/model"));
    } finally {
      await h.cleanup();
    }
  });

  it("ignores pi's unknown/unknown model placeholder", async () => {
    const h = createHarness({ consolidationModel: "test/model" });
    (h.ctx as { model?: unknown }).model = { provider: "unknown", id: "unknown" };
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok((h.execCalls[0]![1] as string[]).includes("test/model"));
    } finally {
      await h.cleanup();
    }
  });

  it("tracks a model switch and consolidates with the latest model", async () => {
    const h = createHarness({ consolidationModel: "operator-only/model" });
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      // Switching after the last turn must still affect the shutdown run.
      h.ctx.model = { provider: "fixture2", id: "switched" };
      h.handlers.get("model_select")!({ type: "model_select", model: h.ctx.model }, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok((h.execCalls[0]![1] as string[]).includes("fixture2/switched"));
    } finally {
      await h.cleanup();
    }
  });

  it("logs the runner failure instead of swallowing it", async () => {
    const h = createHarness({}, undefined, {
      code: 1,
      stdout: "",
      stderr: "No API key found for deepseek.\n",
    });
    const logged: string[] = [];
    const original = console.error;
    console.error = (...args: unknown[]) => void logged.push(args.map(String).join(" "));
    try {
      await h.handlers.get("session_start")!({}, h.ctx);
      await h.handlers.get("agent_end")!(threeTurns, h.ctx);
      await h.handlers.get("session_before_switch")!({}, h.ctx);
      assert.ok(
        logged.some((line) => line.includes("consolidation runner exited with code 1") && line.includes("No API key found")),
        `expected a failure log, got ${JSON.stringify(logged)}`,
      );
    } finally {
      console.error = original;
      await h.cleanup();
    }
  });
});
