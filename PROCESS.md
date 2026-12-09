# PROCESS.md: how I built this with AI, and where it went wrong

## The tools

I built MedCoAI mostly with **Claude Code** in the Claude desktop app. I used it for planning, writing code and tests, debugging, and docs. I decided what to build and checked every change myself, first offline in replay mode (recorded FDA data, no network) and then live against Gemini and openFDA.

I also used the **ECC plugin** for Claude Code. Its `healthcare-phi-compliance` skill shaped how I handle prescriptions, since they're full of personal health information. Its `python-reviewer` agent gave me a second, independent review of the prescription code.

Inside the app, **Gemini 3.1 Flash Lite** does the reading and talking. It turns photos and PDFs into structured data, calls my MCP tools, and writes the replies. A couple of the failures below are Gemini's, not Claude's.

I used **OpenAI Codex** for the initial MCP server, the photo-to-FDA workflow, the first web interface and live tool trace, and the first multi-turn chat. I also used it to test a real OTC package photo through Gemini and openFDA. I used Claude Code later for the prescription workflow and further iterations.

The biggest habit I picked up: one good run proves very little. Whenever something behaved randomly, I ran it several times and counted.

## Where things went wrong

### 1. Gemini quietly "read" a prescription and found nothing on it

I uploaded a sample clinic prescription: four medicines in a table, eight lab tests above it, and a big "SAMPLE / DEMO ONLY" watermark across the page. The trace said "5 steps · 0 tool calls", and the app politely told me it couldn't read any medicines.

When I logged Gemini's raw output, I saw that in 2 out of 3 tries it returned just `{"kind": "prescription"}`. It knew it was looking at a prescription and simply didn't list what was on it. It also grabbed the year from the date at the top of the page and treated it as a recall filter, which nobody had asked for. The problem was my design. I asked for everything in one go (package details, prescription lines, recall settings) and made the medicine list optional, so the lighter model often skipped it.

What made this a good lesson is that Claude had already "fixed" a similar intermittent miss earlier, by rewording the prompt and adding a retry. It looked fine in a few runs, but when I measured it still failed about 1 time in 6, and this document failed far more often than that.

The real fix was to stop asking for everything at once. When the app sees a prescription, it now makes a second call whose only job is listing the medicines, and the list is required. That call is told to look in any Rx list or table, to skip lab tests and watermarks, and never to write down the patient's or doctor's details. A year only counts as a recall filter if it's in the user's question. After the change, 5 out of 5 reads returned all four medicines and none of the lab tests, and I added tests for both problems.

In live mode, the uploaded prescription goes to Gemini for reading. The app excludes patient and prescriber identifiers from the structured information it keeps from the document.

### 2. The drug matching code could confidently show the wrong drug

Claude wrote the code that matches a prescription line to an FDA label, and it only compared the first word of each ingredient. I didn't catch the problem myself. The `python-reviewer` agent did, with concrete examples: "Insulin glargine" could match insulin lispro, and "Potassium citrate" could match potassium chloride. In both cases the app would show the wrong drug's label marked as verified, which is the worst thing a medicine app can do.

The same review found that a medicine with no strength written was still described as "matched by ingredient and strength". In that case the app could even pick an over-the-counter product to stand in for a prescription one.

Now every identifying word has to match, ignoring only salt words like "hydrochloride". Items with no strength are honestly labelled "ingredient only" and prefer prescription products, and extended-release and regular tablets are told apart. When openFDA returns too many records to check, the app says the result is inconclusive instead of claiming the strength doesn't exist. I fixed all eight HIGH and MEDIUM findings from the review and wrote tests for each one using a fake openFDA.

### 3. The model said it had checked something it never checked

While testing live, I asked whether lot 55555 of a recalled eye drop was affected. Gemini answered "I have checked the current FDA recall information … there is no recall record associated with lot 55555", but the trace showed it hadn't called any tool. It had guessed from an earlier search. In another chat it described an empty recall search as "there are no FDA recalls for this product", which says much more than a search over a date range can.

I updated the prompt to ask for a fresh search when the lot, year, or product changes, and to describe an empty result as "nothing found in the dates searched". When Gemini requests a tool call, the server separately checks that each drug name, NDC, and lot number in the request appears in the user's messages or the records gathered in the chat. Rejected calls show up in the trace. In my retest, the same question triggered a real search for lot 55555. In another test, Gemini requested a lookup for drugs nobody had mentioned, and the server rejected it.

### A few smaller ones

- A rejected tool call showed up to the user as a vague "analysis could not be completed". The real error was being swallowed by the MCP client's task group. A new test caught it, and now the real reason comes through.
- In the first redesign, the composer's glow was drawn as a grey box inside the text field. I only noticed it in a screenshot, and moved the glow behind the box.
- Claude added dosing directions to the FDA label tool, and an existing test failed. That test was there on purpose: I'd decided early on that the app shouldn't give dosing. I reverted the change. The app now only quotes a prescription's own directions, word for word.
