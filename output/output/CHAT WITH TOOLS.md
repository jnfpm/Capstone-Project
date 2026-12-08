CHAT WITH TOOLS


CLEAR AML Assistant
An AI decision-support tool for reviewing AML alerts.

notice: Your messages and any alert evidence used by the assistant are sent to the configured AI provider. A full alert review may make up to six additional model calls. Do not enter unnecessary personal or confidential information.


allow: I understand my messages and selected alert evidence may be sent to the configured AI provider.

button: Selected alert row_id (optional)


0


Me:Show me 3 alerts

CLEAR: Here are the first 3 alerts:

row_id	Timestamp	Model score
3733095	2022-09-08 00:01:00	0.0221
3733481	2022-09-08 00:02:00	0.0580
3733754	2022-09-08 00:02:00	0.0250
The model score is a risk ranking from the detection model. It is not proof of wrongdoing. If you want to see what a specific alert contains, give me a row_id and I'll pull its details. If you want a prosecution/defense review of one, I can run that too.

ME: What does the law say about reporting suspicious transactions?

CLEAR: The search results confirm which legal sources cover suspicious transaction reporting, but they don't include the substantive text of the rules.

What the results show:

Directive (EU) 2015/849 (the AMLD) covers suspicious transaction reporting in Articles 33, 34 and 35. The consolidated texts dated 2021-06-30 and 2024-12-30 both list these articles. The directive applies from 2015-06-25 and is repealed with effect from 2027-07-10.
Regulation (EU) 2024/1624 covers reporting of suspicious transactions in Article 9. It was published in the Official Journal on 2024-06-19 and applies generally from 2027-07-10, with some entities from 2029-07-10.
The directive's framework was in force on the 2022-09-08 date of the alerts you asked about. The sources note that national transposition should be checked.
What I can't confirm from these results: the reporting triggers, timing, recipients, or the rules on tipping off. The passages only show article references, so I'd need the full text of those articles to say what they require.

For a decision on a specific alert, please check the full articles and your national implementation with your compliance or legal team. This is general information, not legal advice.

ME: Escalate alert 3733095, transfers look unusual

CLEAR: I recorded an escalate decision for alert 3733095, with your note that the transfers look unusual. There was no previous decision on this alert.

The model score of 0.0221 is a risk ranking, not proof of wrongdoing. If you want, I can pull the alert details or run a prosecution/defense review before the escalation moves forward.

ME: Actually, dismiss it

CLEAR: The system shows that alert 3733095 already has an escalate decision, recorded with your note "transfers look unusual." I haven't replaced it yet.

Do you want me to replace the escalate decision with dismiss? If yes, reply confirm, and I'll record the change.

ME: confirm

CLEAR: I replaced the earlier escalate decision on alert 3733095 with dismiss. The change was recorded at 2026-12-07 17:24:14 UTC.

The previous escalate decision, recorded at 17:23:22 UTC with the note "transfers look unusual," is kept in the record as the previous decision.

The note on the new decision reads: "Analyst changed the earlier escalate decision to dismiss after review." If you want the note to give your reason for dismissing, tell me the wording and I can update it.

TOOL: Tools used: record_analyst_decision

Ask about an alert or request a review.

