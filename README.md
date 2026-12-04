# Assignment Similarity Detector

Compare a class folder of TXT, PDF and Word (.docx) submissions, open any ranked pair, and inspect matching passages side by side. Everything runs on your computer. Selected submissions are held in memory during review.

## Run on your Mac

From the project folder, create an isolated environment and install Streamlit once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Start the app from that same folder each time.

```sh
.venv/bin/python -m streamlit run app.py --server.address localhost
```

Open the local URL printed in Terminal (usually **http://localhost:8501**). Choose your assignment folder to compare its submissions, or use **Try sample folder** for the demo. Press Control-C in Terminal to stop the app.

## Supported submissions

Click Browse to select files, or drag a folder from Finder onto the same upload area. At least two eligible assignments are required. Use **Clear all files** to empty the selection and reset the results. The ranking compares extracted text across formats and keeps the original filenames.

| Format | Text used for comparison |
| --- | --- |
| TXT | UTF-8 text, including files with a byte-order mark. |
| PDF | Selectable text from each page in order. Scanned pages need an OCR text layer. For partially readable PDFs, the passage review reports how many pages contributed no text. |
| Word (.docx) | Body paragraphs and table-cell text in document order. Images, headers, footers and comments are excluded. |

Encrypted PDFs, damaged files, image-only submissions and unsupported formats appear under **Skipped files** with a reason. Export older Word .doc files as .docx. The review shows extracted text; page and table layout can differ from the original. If updating an existing installation, run the requirements install command above once to add the PDF reader.

## Exclude a common prompt

Open **Question and reference answer (optional)** and use **Shared question or template to exclude**, then paste the wording supplied to everyone. Separate independent blocks with a blank line. Each matching full block is excluded everywhere it occurs. Matching ignores case, punctuation and line wrapping. The remaining answer must contain at least 10 words to be ranked. The original submission is still visible and the file header reports how many words were excluded. The detector measures shared wording. A low score can occur when a student rewrites an idea.

## Prepare the short-answer test corpus

The Clough-Stevenson research corpus contains answers to five different questions. Do not upload all its files together: answers to unrelated prompts should not be compared. Download the [dataset ZIP](https://s3.amazonaws.com/video.udacity-data.com/topher/2019/January/5c4147f9_data/data.zip), then split it into one folder per question:

```sh
python3 prepare_dataset.py ~/Downloads/data.zip
```

The script creates `prepared_tasks/task_a` through `task_e`, each containing only answers to that task's question. Upload one `task_*` folder at a time. Category prefixes in filenames (`cut`, `light`, `heavy`, `non`, `orig`) and the matching `task_*_labels.csv` outside the upload folder let you compare the app's results with the corpus labels. `orig` is the source text, not a student submission. Task A asks, “What is inheritance in object-oriented programming?” The corpus has short answers, so some may be skipped if they have fewer than the app's 10-word minimum.

## Review possible paraphrases

Select a folder of English assignments. Optionally paste the expected answer or a lecture example under **Question and reference answer (optional)**. Click **Check for possible paraphrases**. The ordinary wording scores stay visible. Use **Only show pairs with unusual shared passages** to jump to the evidence. Excerpts are shown in the same left/right order as the filenames in the table.

The checker splits the scored answer into passages of six or more words, respecting template boundaries. It compares passage vectors across every eligible pair. It suppresses passages close to the reference or present in at least 30% of submissions (at least three). A candidate must also share at least two uncommon terms outside the reference, including a non-numeric term. Two answers shorter than 25 words each need a shared numeric detail as well. With fewer than five eligible submissions, supply a reference to run the review. These conservative prototype settings can miss entirely reworded material and repeated copying across a large group. A lead needs a teacher’s judgment.

**Try the client-server example.** Upload the included `examples_client_server` folder and use “A client sends a request to a server, and the server sends a response.” as the reference. The example contains four conventional explanations and a pair sharing a distinctive hostel laundry scenario. Open answers 05 and 06 to inspect the passages. Add the text of answer 05 to the reference as a separate paragraph and run the check again to simulate an example taught in class.

**Local setup and deployment.** On macOS, the default engine uses Apple’s English word embeddings via Swift. On Linux, including Streamlit Community Cloud, the app uses `sentence-transformers/paraphrase-MiniLM-L6-v2`; it downloads the model on first startup and runs inference in the app environment. Student text is not sent to the model provider. To use a different local model, set `ASSIGNMENT_SENTENCE_MODEL` to its local directory. Each engine has its own starting similarity cutoff; validate it with labeled examples before using it for real assessment.

## Walk through the sample

Six files yield four eligible submissions and six unique pairs. Open these rows:

| Files | Expected result |
| --- | --- |
| 01 and 02 | The TXT and PDF have identical words, ranked first at 100%. |
| 01 and 03 | The TXT and DOCX score around 41.9%. The teacher can see the shared 20-word paragraph starting with “The shaded tray”. |
| 01 and 04 | Both discuss bean seedlings. They share some vocabulary, with zero qualifying passages. |

Expand **Skipped files** to see the empty file and the three-word submission. The prototype accepts documents with at least 10 words and highlights sequences of at least 6 consecutive matching words. Both thresholds are editable at the top of `detector.py`. They are demo settings and can be tuned on real examples. A batch can contain up to 16 MiB of supported files, measured before text extraction.

## Learn the code in this order

1. **Read the text.** In `file_readers.py`, `read_submission` extracts text from each input format. In `detector.py`, `Document.parse` turns each submission into case-folded word tokens and records each token’s character offsets. Original text is retained for display.
2. **Rank pairs.** In `ranked_pairs`, each word’s weight is its count in that submission times `1 + log((1 + document count) / (1 + documents containing the word))`. A word used across the class carries less weight than an equally frequent word used in a single submission. Each vector is normalized to length one. The dot product of two normalized vectors is their cosine similarity. Four documents give 4 × 3 / 2 = 6 unique pairs.
3. **Explain a match.** In `evidence`, a six-word sliding window finds shared sequences. `highlighted_parts` merges overlapping windows and maps them back to the original spelling and punctuation. `longest_run` measures the longest shared consecutive sequence that meets the threshold.
4. **Follow a click.** In `app.py`, Streamlit’s file uploader passes the submissions to `analyze`. The app keeps the ranked batch in the current session. Selecting a table row calls `show_passages` for that pair. A teacher can open a low-scoring pair to investigate local overlap.
5. **Check a change.** Run `python3 -m unittest -v`. Try adding a unique sentence to file 02 and predict how the score and longest match will change.

A 100% vocabulary score is possible when the words appear in different orders. The passage view shows which word sequences actually match. The score does not establish authorship or copying. Prompts omitted from the exclusion field may also appear as matches. Paraphrase review can miss examples with little shared vocabulary, word-order changes that reverse meaning, and details too common to stand out in the class.
