# Security

## Reporting a problem

If you find a security problem in Helio, please report it privately to the maintainer (sjm208 on GitHub) rather than in a public issue. Include what you found, how to reproduce it, and the version or commit.

## What is checked

- **Dependencies:** [pip-audit](https://github.com/pypa/pip-audit) checks every dependency against the Python Packaging Advisory Database and OSV.
- **Code:** [Bandit](https://github.com/PyCQA/bandit) scans the source for common security issues. Medium and high findings fail the check. Where Bandit flags something that is intended, the line carries a `# nosec` comment saying why.
- **History:** the repository history has been scanned with [gitleaks](https://github.com/gitleaks/gitleaks) for committed secrets.

pip-audit and Bandit run on every push and weekly in [.github/workflows/security.yml](.github/workflows/security.yml).
