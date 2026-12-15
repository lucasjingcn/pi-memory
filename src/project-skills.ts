import { lstatSync, mkdirSync, readFileSync, readdirSync, realpathSync, renameSync, unlinkSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { randomUUID } from "node:crypto";

const slugPattern = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const limit = 20;
const credential = /(?:PRIVATE KEY-----|\b(?:sk-|ghp_|xoxb-)[a-z0-9_-]{12,}|\b(?:password|secret|token|api[_ -]?key)\s*[:=]\s*\S+|:\/\/[^\s/]+:[^\s/]+@)/i;

interface Candidate {
  name: string;
  description: string;
  body: string;
  evidence: string;
}

interface Skill {
  name: string;
  description: string;
  body: string;
  path: string;
  version: number;
}

function safeDir(parent: string, name: string, create: boolean): string {
  const path = join(parent, name);
  if (create) {
    try { mkdirSync(path, { mode: 0o700 }); }
    catch (err) { if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err; }
  }
  if (!lstatSync(path).isDirectory() || realpathSync(path) !== path) throw new Error("unsafe skill directory");
  return path;
}

function projectDir(db: string, slug: string, create: boolean): string {
  if (!slugPattern.test(slug) || slug.length > 64) throw new Error("invalid project slug");
  return safeDir(safeDir(realpathSync(dirname(db)), "skills", create), slug, create);
}

function readSkills(root: string): Skill[] {
  const items: Skill[] = [];
  for (const name of readdirSync(root).sort()) {
    if (!slugPattern.test(name)) continue;
    try {
      const path = join(safeDir(root, name, false), "SKILL.md");
      const info = lstatSync(path);
      if (!info.isFile() || info.size > 16_000) continue;
      const text = readFileSync(path, "utf8");
      const match = /^---\nname: ([a-z0-9-]+)\ndescription: (.+)\nmetadata:\n  pi-memory-version: "([1-9]\d*)"\n---\n\n([\s\S]+)$/.exec(text);
      if (!match || match[1] !== name) continue;
      const description: unknown = JSON.parse(match[2]);
      if (typeof description !== "string") continue;
      items.push({ name, description, body: match[4].trim(), path, version: Number(match[3]) });
    } catch { /* Ignore unsafe or unmanaged files. */ }
  }
  return items;
}

export function listProjectSkills(db: string, slug: string): Skill[] {
  try { return readSkills(projectDir(db, slug, false)).slice(0, limit); }
  catch { return []; }
}

function parseCandidate(input: unknown): Candidate | undefined {
  if (!input || typeof input !== "object") return;
  const { name, description, body, evidence } = input as Partial<Candidate>;
  if (typeof name !== "string" || name.length > 64 || !slugPattern.test(name)) return;
  if (typeof description !== "string" || !description.trim() || description.length > 240 || /[\r\n]/.test(description)) return;
  if (typeof body !== "string" || body.trim().length < 30 || body.length > 3000 || body.trimStart().startsWith("---")) return;
  if (typeof evidence !== "string" || evidence.trim().length < 12 || evidence.length > 600) return;
  if (credential.test(`${description}\n${body}\n${evidence}`)) return;
  return { name, description: description.trim(), body: body.trim(), evidence: evidence.trim() };
}

export function applyProjectSkill(db: string, slug: string, input: unknown): { name: string; action: "created" | "updated" } | undefined {
  const candidate = parseCandidate(input);
  if (!candidate) return;
  const normalize = (description: string) => description.toLowerCase().replace(/\s+/g, " ");
  let lock: string | undefined;
  let temporary: string | undefined;
  try {
    const root = projectDir(db, slug, true);
    const lockPath = join(root, ".write-lock");
    writeFileSync(lockPath, "", { flag: "wx", mode: 0o600 });
    lock = lockPath;
    const skills = readSkills(root);
    const existing = skills.find(s => s.name === candidate.name) ?? skills.find(s => normalize(s.description) === normalize(candidate.description));
    if (existing?.body === candidate.body && existing.description === candidate.description) return;
    if (!existing && readdirSync(root).filter(name => slugPattern.test(name)).length >= limit) return;
    const name = existing?.name ?? candidate.name;
    const dir = safeDir(root, name, true);
    const path = join(dir, "SKILL.md");
    if (lstatSync(path, { throwIfNoEntry: false }) && !existing) return;
    temporary = join(dir, `.pending-${randomUUID()}`);
    const version = (existing?.version ?? 0) + 1;
    const text = `---\nname: ${name}\ndescription: ${JSON.stringify(candidate.description)}\nmetadata:\n  pi-memory-version: "${version}"\n---\n\n${candidate.body}\n`;
    writeFileSync(temporary, text, { flag: "wx", mode: 0o600 });
    renameSync(temporary, path);
    temporary = undefined;
    return { name, action: existing ? "updated" : "created" };
  } catch {
    return;
  } finally {
    for (const path of [temporary, lock]) {
      if (path) { try { unlinkSync(path); } catch { /* The target was not published. */ } }
    }
  }
}
