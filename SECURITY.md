# Security and credential handling

Do not commit private keys, credentials, environment secrets or personal credential documents. A private SSH key was discovered in the public history during repository review; the current update removes credential-related tracked files and adds ignore rules. **Removal from the current tree does not revoke a key or erase Git history.** The owner must revoke/replace the exposed key wherever it was authorized and review historical exposure. History rewriting, access revocation and credential rotation are separate owner actions; they are not claimed complete here.

Do not paste key contents into issues or logs. Report suspected exposure privately to the repository owner. The existing repository contents are not a source of authentication credentials for these tools.
