# PU FYP Regulations Assistant

Answers BSCS Final Year Project questions using only the documents in the Drive folder `PU_FYP_guidelines`.

## Architecture
    Drive folder -> document_loader -> text_processor -> embeddings -> FAISS (data/faiss_index)
    question -> embed -> top 5 -> threshold -> Groq answer (claims + quotes)
             -> quote/number check -> second model check -> answer with citations, or the fallback

The answer shown to students is assembled only from claims that passed both checks.
This reduces unsupported answers; it does not make them impossible.

## Google setup (once)
1. Google Cloud Console: create a project, then enable **Google Drive API**.
2. IAM & Admin > Service Accounts: create one (no project roles), then Keys > Add key > JSON.
   Keep the file private. If your organisation blocks key creation, use a personal Google account.
3. Share `PU_FYP_guidelines` with the service account's `client_email` as **Viewer**. Keep link sharing off.
4. Copy the folder ID from its URL (`/folders/<ID>`) into `DRIVE_FOLDER_ID`.

Only PDF, DOCX and TXT are read. Native Google Docs are ignored (download them as DOCX and upload).
Subfolders are not scanned.

## Run locally
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill it in
    streamlit run app.py
Administration is at `/admin`. Tests: `pip install pytest && python -m pytest -q`.

## Keeping the index on Streamlit Community Cloud
Local storage there is not permanent. On start the app uses the local index, else restores a
snapshot from Drive, else rebuilds from the documents (which embeds them again).
To enable snapshots: upload any small placeholder file named `pu_fyp_index.zip` to your Drive
(not inside the guidelines folder), share it with the service account as **Editor**, and set
`INDEX_SNAPSHOT_FILE_ID`. Share it with nobody else: it contains the document text.
Synchronization is manual (`/admin`), except when the app has to initialise itself.

## GitHub
    git init && git add . && git status     # confirm that secrets.toml and key files are absent
    git commit -m "PU FYP Regulations Assistant"
    git branch -M main
    git remote add origin https://github.com/<you>/PU_FYP_Assistant.git
    git push -u origin main
Create the empty repository on github.com first (private is recommended).

## Deploy
1. share.streamlit.io > Create app > pick the repository, branch `main`, file `app.py`.
2. Advanced settings: Python **3.12**; paste your `secrets.toml` contents into Secrets.
3. Deploy, open the app, then check `/admin`.
4. Set who can view the app under Share settings. Anyone who can use the chat can read quoted excerpts.

## Colab and production
Colab is a temporary workbench with secrets in Colab's key panel. Production runs `app.py`
from GitHub, reads Streamlit Secrets, and may restart or sleep at any time.

## Troubleshooting
| Symptom | What to do |
|---|---|
| Build runs out of memory or disk | Add `--extra-index-url https://download.pytorch.org/whl/cpu` and a CPU torch pin to requirements.txt |
| Folder not found / 404 | Share the folder with `client_email`; check `DRIVE_FOLDER_ID` |
| `invalid_grant` or bad key | Re-paste `private_key` in triple quotes, or create a new key |
| Snapshot upload fails | The placeholder file must be shared as Editor |
| Rate limit message | The free tier allows few questions per minute; wait, or upgrade |
| Model not found | Check Groq's deprecations page and change `GROQ_MODEL` |
| "OCR required" | OCR the scanned PDF, upload it again, synchronize |
| Secrets such as DRIVE_FOLDER_ID ignored | Put them above the `[google_service_account]` table |

## Testing and calibration
`tests/eval_questions.json` holds 16 questions in five categories. The labels are **guesses until
you check them against your documents**: edit questions and categories first.

    python evaluate.py calibrate   # choose SIMILARITY_THRESHOLD
    python evaluate.py run         # takes several minutes; then review eval_results.json

Record: pass rate, wrong answers given to unsupported questions (target 0), relevant questions
wrongly refused, and citations that do not match the page.

## Limitations
- Each question is independent; follow-ups such as "and for groups?" lack context.
- A chunk never crosses a page, so a rule split over two pages may be answered as partial or not at all.
- Tables in PDFs may extract in an odd order. The embedding model is intended for English.
- Retrieved text is sent to Groq. Confirm that this is acceptable for your documents.
- The admin password is a simple control, not university single sign-on.
