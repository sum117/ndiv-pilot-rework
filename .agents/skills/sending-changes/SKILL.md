---
name: sending-changes
description: Opens issues and pull requests for Pilot Rework in the form the repository expects, with before and after pictures. Use when reporting a fault, writing down a task, preparing a branch, opening or updating a pull request.
---

# Sending changes

## An issue

Search the open ones first. Then pick the form in `.github/ISSUE_TEMPLATE/`:

- `problem.yml`: something looks broken. Needs a picture, the pilot, the clothes and the versions.
- `idea.yml`: a wish.
- `task.md`: work that ends in one pull request. "Done when" names a result that somebody can see.

## A pull request

1. One issue, one pull request. Branch from the current `main`.
2. Build with `./build.py`. Check with the skill `testing-the-mod`.
3. Take the same picture from `main` and from your branch: same pilot, same clothes, same camera, same light. Movement needs a short video of each too.
4. Fill in `.github/pull_request_template.md`. The title says what changes for the player: "The braid no longer goes into the bomber jacket".
5. Attach the pictures, don't commit them:

   ```sh
   gh pr create --title "..." --body-file body.md --attach before.png --attach after.png
   ```

   Name each file in its section, like `![before](./before.png)`. If your version of `gh` has no `--attach`, drop the files into the text on the website.

End the text with the model and the tool that did the work, if an agent did it.
