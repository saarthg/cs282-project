import collections,csv,json,re,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
facts=json.loads((ROOT/'counts.json').read_text())
# Ordered rules classify the format named in doc_type, not document contents.
rules=[
 ('Interviews & scripts',r'interview|transcript|\bscripts?\b|podcast|documentary|audio|video|recording|broadcast|Q&A|radio.*segment'),
 ('Letters & correspondence',r'\bletters?\b|correspond|memorand|\bmemo\b|email|e-mail|diary|journal entry|personal journal'),
 ('Marketing & publicity',r'press release|press kit|media kit|press briefing|public relations|advertis.*(?:brief|plan|campaign|storyboard)|advertisement|brochure|flyer|promotional|marketing|prospectus|endorsement|brand identity|branding|brand guideline'),
 ('Plans & strategy',r'\bplans?\b|planning|strateg|roadmap|initiative|project overview'),
 ('Technical documentation',r'specification|technical|engineering|patent|FAQ|checklist|troubleshoot|procedure|warranty|compatibility|schematic|diagram|software.*document|source.*document'),
 ('Guides & teaching',r'guide|manual|handbook|curriculum|lesson|syllabus|textbook|tutorial|workbook|training module|educational module|instruction|lesson|educational resource|course outline|teaching|handout|toolkit|quiz|training material|educational.*presentation'),
 ('Profiles & reference',r'biograph|profile|encyclop|reference|dictionary|chronolog|timeline|fact sheet|obituar|career (?:overview|summary)|bibliograph|glossary|genealog|memoir|personal.*history|chronicle|language background|linguistic background'),
 ('Records & administration',r'proposal|application|contract|agreement|policy|resolution|regulation|certificate|certification|charter|bylaw|budget|permit|consent|invoice|receipt|form\b|minutes|records?\b|declaration|proclamation|decree|legislation|compliance|disclosure|job posting|job description|citation|award|notice|legal|legislative|filing|treaty|roster|administrative|executive order|government.*statement|official.*statement'),
 ('Culture & exhibits',r'museum|exhibit|catalog|catalogue|archiv|plaque|monument|commemorat|tribute|retrospective|gallery|heritage'),
 ('Research & scholarship',r'academic|research|thesis|dissertation|scholar|journal article|journal paper|scientific|symposium paper|conference paper|working paper|white paper|peer.review|study|criticism|proceedings|paper'),
 ('Reports & analysis',r'report|analysis|assessment|survey|case study|evaluation|review|audit|benchmark|dashboard|statistics|statistical|impact study|comparative|performance summary|summary|results|forecast|comparison|recap|demographics'),
 ('News & commentary',r'article|news|blog|editorial|magazine|op.ed|opinion|commentary|essay|critique|reflection|feature story|column|social media|forum|discussion|bulletin|fanzine|press clipping|cover story'),
 ('Events & speeches',r'speech|keynote|address|event|festival|ceremony|conference|lecture|seminar|webinar|workshop|program|itinerary|announcement|invitation|agenda|schedule|presentation'),
]
def classify(label):
 return next((group for group,pattern in rules if re.search(pattern,label,re.I)), 'Other formats')
groups=[group for group,_ in rules]+['Other formats']
all_counts=collections.defaultdict(lambda:[0,0]); labels=collections.defaultdict(set);audit=[]
for f in facts:
 grouped={g:[0,0] for g in groups}
 for label,a,b in f['formats']:
  g=classify(label);grouped[g][0]+=a;grouped[g][1]+=b
  all_counts[g][0]+=a;all_counts[g][1]+=b;labels[g].add(label)
  audit.append([f['case_id'],f['subject'],label,g,a,b])
 assert sum(v[0] for v in grouped.values())==f['counts']['false']
 assert sum(v[1] for v in grouped.values())==f['counts']['true']
 f['families']=grouped
assert sum(sum(v) for v in all_counts.values())==205126
with (ROOT/'format-classification.csv').open('w') as out:
 w=csv.writer(out);w.writerow(['case_id','subject','original_doc_type','approximate_family','false_documents','true_documents']);w.writerows(audit)
(ROOT/'grouped-counts.json').write_text(json.dumps({'facts':facts,'overall':all_counts,'families':groups},ensure_ascii=False,separators=(',',':')))
for g in sorted(groups,key=lambda g:-sum(all_counts[g])):
 print(g,all_counts[g],len(labels[g]),'labels')
 if g=='Other formats':print('Other examples:',', '.join(sorted(labels[g])[:25]))
