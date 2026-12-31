---
name: releasing
description: Makes a release of Pilot Rework - version, changelog, build, test in the game, VirusTotal scan, tag, GitHub release and board. Use when the owner asks for a new version, or to repair the notes of an existing release. Never publishes without the owner's yes.
---

# Releasing

Versions are `v1`, `v1.1`, `v2`: a new number in front for new parts, one behind the dot for repairs. The file is always called `pilot_rework.zip`, because the download link in the README relies on that name.

1. **Version.** Set `version` in `mod/mod.json` and bring `mod/README.txt` up to date, with its list of known limits. Move the changes to a new entry in `CHANGELOG.md`.
2. **Build** from a fresh clone with the Mixamo files in `source/mixamo/`: `./build.py`.
3. **Test** that zip in the game, both bodies, with the skill `testing-the-mod`.
4. **Scan.** Every release has a VirusTotal scan of exactly the file that people download.
   - Upload the zip on https://www.virustotal.com/gui/home/upload. The page may ask for a captcha, and only a person may solve it. Ask the owner.
   - The report is at `https://www.virustotal.com/gui/file/<SHA-256 of the zip>`. Wait until the scan is complete.
   - If an engine flags something, stop and tell the owner which engine and what it says. Don't publish before that is settled.
5. **Notes.** Fill in [release-notes.md](references/release-notes.md).
6. **Ask the owner.** Show the notes and the scan. Go on after a yes.
7. **Publish.** The tag sits on the commit that built the zip.

   ```sh
   git tag -a v2 -m "Pilot Rework v2" && git push origin v2
   gh release create v2 out/pilot_rework.zip --title "Pilot Rework v2" --notes-file notes.md --verify-tag
   ```
8. **Check.** Download the zip from the release page and compare its SHA-256 with the notes. Close the issues that are done and move them on the board.
