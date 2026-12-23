"use strict";
// shortcut: `words` only spots English. Add other languages when someone asks about business in them.
// Published ideas in our own words, each with a page to read more. Not quotes, and not endorsed by these people.
const TEACHERS = [
  { name: "Alex Hormozi", words: /\b(hormozi|offer|price|pricing|sell|selling|sales|leads?|customers?|clients?)\b/i, topic: "Offers and leads", ideas: [
    "Value equation: an offer is worth more when the result is bigger and more certain, and less when it takes longer or needs more effort. Improve any of the four before cutting the price.",
    "Strong offer: start from the change the customer wants, list everything that could stop them, solve each one, then add a guarantee that lowers their risk.",
    "Core four ways to get leads: message people who know you, post free content, message strangers who fit, run paid ads. Summaries suggest starting with people who know you.",
  ], links: ["https://www.shortform.com/blog/grand-slam-offers/", "https://www.shortform.com/blog/100m-leads-alex-hormozi/"] },
  { name: "Gary Vaynerchuk", words: /\b(gary|vee|vaynerchuk|content|posts?|posting|social media|instagram|tiktok|youtube|followers)\b/i, topic: "Content and attention", ideas: [
    "Give before you ask: share useful or entertaining things several times before you try to sell. Giving first still doesn't entitle you to the sale.",
    "Document, don't create: record what you are already doing and learning, so you never run out of things to post.",
    "Attention is the thing to win: go where people are looking while it is still cheap to reach them.",
  ], links: ["https://finance.yahoo.com/news/document-don-t-create-creating-145922376.html", "https://www.inc.com/inc-masters/gary-vaynerchuk-at-his-best-jab-jab-jab-right-hook.html"] },
  { name: "Elon Musk", words: /\b(elon|musk|simplify|automate|process|requirements?|workflow)\b/i, topic: "Building and simplifying", ideas: [
    "Five steps, in this order: question every requirement and who asked for it, delete parts and steps, simplify what is left, speed it up, automate last.",
    "If you never have to add anything back, you did not delete enough.",
    "Do not improve something that should not exist, and do not automate a broken process.",
  ], links: ["https://fs.blog/elon-musk-the-algorithm/", "https://cleantechnica.com/2021/08/16/elon-musk-reveals-his-5-step-engineering-protocol/"] },
  { name: "Naval Ravikant", words: /\b(naval|ravikant|wealth|rich|career|make money)\b/i, topic: "Long-term wealth", ideas: [
    "Specific knowledge: build skills that come from your own curiosity and are hard to teach, because what can be taught to anyone can replace you.",
    "Accountability: put your own name on your work; that is what earns you trust and leverage.",
    "Be suspicious of get-rich-quick plans: usually the seller is the one getting rich.",
  ], links: ["https://nav.al/specific-knowledge", "https://nav.al/accountability"] },
  { name: "Seth Godin", words: /\b(godin|marketing|audience|brand|newsletter)\b/i, topic: "Marketing with trust", ideas: [
    "Smallest viable audience: serve the smallest group that could sustain the project, and serve it so well that they tell others.",
    "Permission marketing: talk to people who want to hear from you, and earn that right over time.",
  ], links: ["https://dma.org.uk/article/go-big-by-going-small-finding-your-smallest-viable-audience", "https://www.shortform.com/blog/definition-of-permission-marketing/"] },
  { name: "Russell Brunson", words: /\b(brunson|funnel|upsell|value ladder|premium)\b/i, topic: "Growing each customer", ideas: [
    "Value ladder: line up offers from free, to a first small purchase, to the main offer, to a premium one, each giving more help than the last.",
    "The free step has to be useful by itself, or nobody climbs to the next one.",
  ], links: ["https://supplygem.com/russell-brunson-value-ladder/"] },
];
