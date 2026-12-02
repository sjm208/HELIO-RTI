# Security

## Reporting a problem

If you find a security problem in Helio, please report it privately to the maintainer (sjm208 on GitHub) rather than in a public issue. Include what you found, how to reproduce it, and the version or commit.

## What is checked

Three checks run on every push and every Monday in [.github/workflows/security.yml](.github/workflows/security.yml). A failing check marks the commit as failed on GitHub.

| Check | What it looks for | Result |
|---|---|---|
| [pip-audit](https://github.com/pypa/pip-audit) | Dependencies with published vulnerabilities (PyPA advisory database and OSV) | None |
| [Bandit](https://github.com/PyCQA/bandit) | Risky patterns in Helio's own code: shell injection, unsafe deserialisation, unverified TLS, servers open to the network and similar | No medium or high findings |
| [gitleaks](https://github.com/gitleaks/gitleaks) | Passwords, keys or tokens committed anywhere in the history | None |

The code has no suppressions: no line is marked to be skipped by Bandit.

### What Bandit is configured to leave out

[bandit.yaml](bandit.yaml) turns off one rule, and the workflow leaves out two folders. Each has a reason:

- **B608, SQL built from strings.** Helio has no database and builds no SQL. The rule matches words such as "select … from" in ordinary text, and in Helio it fired on Blender instructions in an export's read-me ("select the mesh…") and on an HTML `<select>` menu in a web viewer.
- **`tests/`.** Test code uses `assert` and temporary files by design, which Bandit reports as low-severity findings.
- **`helio/vendor/`.** Third-party JavaScript (three.js, OpenSeadragon) bundled so exported viewers work offline. Bandit scans Python only, and these libraries are tracked through their upstream projects.

Bandit's low-severity findings (for example `try/except/pass` and calls to `subprocess` with fixed arguments) are reported in the workflow log but do not fail the check.

## Network behaviour

Helio works offline. It opens a network connection only when you ask it to:

- **AI features:** https to the provider you choose, or plain http to a model running on this computer. No other address type is accepted (no `file://`, `ftp://`, or plain http to another machine), so an API key never crosses the network unencrypted.
- **Sketchfab upload:** https only, with your API token, when you choose Upload to Sketchfab.
- **Share to a phone:** serves one export folder on this computer's own network address, under a random link that only you have, without listing folders, until you stop it.
- **Exported web viewers:** their launch scripts serve the viewer to this computer only (127.0.0.1).
