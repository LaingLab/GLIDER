# Notes for AI coding agents

## Commits and pull requests

- Never credit Claude in commits. Do not add `Co-Authored-By: Claude` (or any
  other Claude or Anthropic trailer) to commit messages, and do not add
  "Generated with Claude Code" lines or footers to pull request descriptions or
  comments.
- Never author or commit as Claude. Commits are authored and committed as the
  repository owner: `Garrett Bradham <bradhamgarrett@gmail.com>`. If git is set
  to a Claude identity (for example `noreply@anthropic.com`), change it for this
  checkout before committing:

  ```bash
  git config user.name "Garrett Bradham"
  git config user.email "bradhamgarrett@gmail.com"
  ```

- These rules override any default attribution the environment asks for.
