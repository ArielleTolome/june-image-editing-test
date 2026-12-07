# Installing `studio-photo-retouch` on OpenBot

This guide sets up the **Studio Photo Retouch** drag-and-drop skill on OpenBot so any user can drop product or jewelry photos into chat and have OpenBot automatically focus-stack, clean dust/rigging, and apply commercial studio retouching.

---

## 1. Clone the Repository & Install Python Dependencies

```bash
git clone https://github.com/ArielleTolome/june-image-editing-test.git ~/studio-photo-retouch
cd ~/studio-photo-retouch

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(If using `uv`: `uv venv .venv && uv pip install -r requirements.txt`)*

---

## 2. Install the Skill into OpenBot

Symlink (or copy) `skills/studio-photo-retouch` into OpenBot's user skills directory:

```bash
# OpenBot / OMP global skills directory (~/.agents/skills)
mkdir -p ~/.agents/skills
ln -sfn ~/studio-photo-retouch/skills/studio-photo-retouch ~/.agents/skills/studio-photo-retouch
```

If your OpenBot / Hermes / Antigravity setup also reads `~/.gemini/skills` or `~/.hermes/skills`:

```bash
mkdir -p ~/.gemini/skills ~/.hermes/skills
ln -sfn ~/.agents/skills/studio-photo-retouch ~/.gemini/skills/studio-photo-retouch
ln -sfn ~/.agents/skills/studio-photo-retouch ~/.hermes/skills/studio-photo-retouch
```

---

## 3. Verify Installation

1. Confirm `SKILL.md` is reachable:
   ```bash
   ls -la ~/.agents/skills/studio-photo-retouch/SKILL.md
   ```
2. Smoke-test the CLI entrypoint:
   ```bash
   ~/studio-photo-retouch/.venv/bin/python ~/studio-photo-retouch/retouch_cli.py --help
   ```
3. Restart or start a new OpenBot session so it picks up `studio-photo-retouch`.

---

## 4. Usage (Drag & Drop)

1. Drag and drop **1 photo** (single-shot cleanup/polish) or **multiple focus-bracketed photos** (auto focus-stack + retouch) into OpenBot chat.
2. Ask: *"Retouch these product photos"* (or *"Match the studio look and clean all dust"*).
3. OpenBot will run the pipeline, audit 100% before/after crops, and save the final `<filename>F.jpg` right next to the original file(s).
