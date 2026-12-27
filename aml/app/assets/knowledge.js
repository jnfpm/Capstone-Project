(() => {
  const root = document.getElementById("aml-hub");
  if (!root || root.dataset.ready) return;
  root.dataset.ready = "true";
  const find = selector => root.querySelector(selector);
  const fan = [[105,40],[105,120],[105,200],[360,120]];
  const diamond = [[50,120],[240,40],[240,200],[430,120]];
  // Each transfer gives the sender, recipient, fictional USD amount and observation.
  const patterns = [
    {
      name: "Fan-in", nodes: fan,
      summary: "Several accounts send funds to one recipient.",
      steps: [
        ["A","D",1200,"D receives the first payment from A."],
        ["B","D",850,"A second sender pays the same recipient."],
        ["C","D",950,"D has now received $3,000 from three different accounts."]
      ],
      check: "Does D routinely collect payments from customers? Do the amounts match invoices?",
      limit: "A shared recipient does not show that the senders coordinated their payments."
    },
    {
      name: "Fan-out", nodes: fan.map(([x,y]) => [480-x,y]),
      summary: "One account distributes funds to several recipients.",
      steps: [
        ["D","A",800,"D makes the first payment to A."],
        ["D","B",950,"D sends another payment to a different recipient."],
        ["D","C",650,"D has paid three recipients in quick succession."]
      ],
      check: "Do the recipients and payment dates match D’s usual payroll or supplier payments?",
      limit: "Multiple payments alone do not establish an intent to evade controls."
    },
    {
      name: "Cycle", nodes: diamond,
      summary: "A chain of transfers ends at the starting account.",
      steps: [
        ["A","B",2500,"A sends a payment to B."],
        ["B","D",2450,"B pays D shortly after receiving a similar amount."],
        ["D","C",2400,"D extends the chain by paying C."],
        ["C","A",2350,"C pays A, closing the loop between the four accounts."]
      ],
      check: "What obligations explain each payment, particularly the last payment to A?",
      limit: "The loop does not prove that the same funds returned to A."
    },
    {
      name: "Random", nodes: [[48,85],[165,195],[245,38],[322,155],[430,75]],
      summary: "Transfers follow an irregular route between accounts.",
      steps: [
        ["A","B",760,"A pays B, starting the observed sequence."],
        ["B","D",320,"B sends a smaller payment to D."],
        ["D","C",510,"D pays C more than D received from B."],
        ["C","A",115,"C reconnects with A for a much smaller amount."],
        ["A","E",680,"A then pays a new recipient outside the earlier group."]
      ],
      check: "Can the account histories and payment records explain these changing counterparties?",
      limit: "An irregular route does not establish that the transfers share a purpose."
    },
    {
      name: "Scatter-gather", nodes: diamond,
      summary: "One sender pays intermediaries who then pay a common recipient.",
      steps: [
        ["A","B",1700,"A sends the first payment to B."],
        ["A","C",1300,"A also pays C, creating a second route."],
        ["B","D",1650,"B pays D shortly after receiving funds from A."],
        ["C","D",1250,"Both routes now reach D, which received $2,900 in total."]
      ],
      check: "Why are B and C both involved? Do their records explain the amounts paid to D?",
      limit: "Similar amounts and timing cannot establish the source of D’s receipts."
    },
    {
      name: "Gather-scatter", nodes: [[55,45],[55,195],[240,120],[425,45],[425,195]],
      summary: "One account collects funds before paying several recipients.",
      steps: [
        ["A","C",900,"C receives funds from A."],
        ["B","C",1600,"A payment from B brings C’s observed receipts to $2,500."],
        ["C","D",1050,"C begins paying other accounts."],
        ["C","E",1400,"C has paid two recipients a combined $2,450."]
      ],
      check: "Is C a payment processor? Do settlement records explain both sides of the activity?",
      limit: "The totals do not show whether C used earlier balances to make these payments."
    },
    {
      name: "Bipartite", nodes: [[98,45],[98,195],[382,45],[382,195]],
      summary: "A group of senders pays an overlapping group of recipients.",
      steps: [
        ["A","C",400,"A pays C in the receiving group."],
        ["A","D",750,"A also pays D."],
        ["B","C",620,"B shares one recipient with A."],
        ["B","D",490,"Both senders have now paid both recipients."]
      ],
      check: "Do the senders share suppliers or a documented business relationship?",
      limit: "Overlapping recipients do not establish common ownership."
    },
    {
      name: "Stack", nodes: [[46,50],[46,190],[240,50],[240,190],[434,50],[434,190]],
      summary: "Transfers connect successive layers of account groups.",
      steps: [
        ["A","C",800,"A pays C in the middle layer."],
        ["B","C",350,"C also receives a payment from B."],
        ["A","D",450,"A pays a second account in the middle layer."],
        ["B","D",600,"Both middle accounts now have two senders."],
        ["C","E",700,"C pays E in the final layer."],
        ["C","F",420,"C sends a separate payment to F."],
        ["D","E",380,"E receives a second payment, this time from D."],
        ["D","F",610,"Both final recipients have payments from both middle accounts."]
      ],
      check: "What service does each intermediary provide? Are the payments consistent with that role?",
      limit: "The layers alone cannot establish who ultimately controls the accounts."
    }
  ];

  // Draw the same geometry for the previews and the step-by-step view.
  function diagram(pattern, step) {
    const preview = step === undefined;
    const letter = i => String.fromCharCode(65+i);
    const radius = preview ? 19 : 21;
    const paths = pattern.steps.map(([from,to], i) => {
      const [x,y] = pattern.nodes[from.charCodeAt(0)-65];
      const [u,v] = pattern.nodes[to.charCodeAt(0)-65];
      const angle = Math.atan2(v-y,u-x)*180/Math.PI;
      const end = Math.hypot(u-x,v-y)-radius-4;
      const state = preview ? "preview" : i === step ? "active" : i < step ? "past" : "future";
      return `<g transform="translate(${x} ${y}) rotate(${angle})" class="${state}">
        <path d="M${radius+3} 0 H${end-10}" fill="none" stroke="currentColor"/>
        <path d="M${end} 0 l-14 -7 v14 Z" fill="currentColor"/>
        ${i === step ? `<circle r="6" fill="#6b3fde" style="--start:${radius+4}px;--end:${end-10}px"/>` : ""}
      </g>`;
    });
    if (!preview) paths.push(...paths.splice(step,1));
    const nodes = pattern.nodes.map(([x,y],i) => {
      const active = preview || pattern.steps[step].slice(0,2).includes(letter(i));
      return `<g transform="translate(${x} ${y})" class="${active ? "highlight" : ""}">
        <circle r="${radius}"/>${preview ? "" : `<text text-anchor="middle" y="6">${letter(i)}</text>`}
      </g>`;
    });
    return `<svg viewBox="0 0 480 240" aria-hidden="true">${paths.join("")}${nodes.join("")}</svg>`;
  }

  let index = 0, step = 0, timer;
  const play = find("#play");
  const search = find("input");
  const cards = patterns.map((pattern,i) => {
    const card = document.createElement("button");
    card.innerHTML = `<strong>${pattern.name}<span aria-hidden="true">↗</span></strong>
      ${diagram(pattern)}<span>${pattern.summary}</span>`;
    card.onclick = () => openPattern(i);
    find(".hub-grid").append(card);
    return card;
  });
  const normalize = value => value.toLowerCase().replace(/[-\s]/g,"");
  search.oninput = () => {
    cards.forEach((card,i) => {
      card.hidden = !normalize(patterns[i].name + patterns[i].summary).includes(normalize(search.value));
    });
    find("#no-results").hidden = cards.some(card => !card.hidden);
  };

  function pause() {
    clearInterval(timer);
    timer = null;
    find("#diagram").classList.add("paused");
    play.textContent = step === patterns[index].steps.length-1 ? "Replay" : "Play";
    find("#replay").hidden = !step || play.textContent === "Replay";
  }

  function showStep(n) {
    const pattern = patterns[index];
    step = n;
    const [from,to,amount,note] = pattern.steps[n];
    const time = "09:" + String(n*5).padStart(2,"0");
    find("#diagram").innerHTML = diagram(pattern,n);
    find("#transfer").innerHTML = `<strong>Transfer ${n+1} of ${pattern.steps.length} · ${time}</strong>
      <h3>${from} → ${to} · USD ${amount.toLocaleString("en-US")}</h3><p>${note}</p>`;
    find("#prev-step").disabled = !n;
    find("#next-step").disabled = n === pattern.steps.length-1;
    if (!timer) pause();
  }

  function start() {
    if (step === patterns[index].steps.length-1) showStep(0);
    find("#diagram").classList.remove("paused");
    find("#replay").hidden = false;
    play.textContent = "Pause";
    timer = setInterval(() => {
      if (!root.isConnected || step === patterns[index].steps.length-1) pause();
      else showStep(step+1);
    }, 3200);
  }

  function openPattern(i) {
    pause();
    index = (i+patterns.length)%patterns.length;
    const pattern = patterns[index];
    find("#catalogue").hidden = true;
    find("#simulation").hidden = false;
    const heading = find("#simulation h2");
    heading.textContent = pattern.name;
    find("#summary").textContent = pattern.summary;
    find("#check").textContent = pattern.check;
    find("#limit").textContent = pattern.limit;
    showStep(0);
    heading.focus({preventScroll:true});
    find("#simulation").scrollIntoView({block:"nearest"});
  }

  play.onclick = () => timer ? pause() : start();
  find("#replay").onclick = () => { pause(); showStep(0); start(); };
  find("#prev-step").onclick = () => { pause(); showStep(step-1); };
  find("#next-step").onclick = () => { pause(); showStep(step+1); };
  find("#previous").onclick = () => openPattern(index-1);
  find("#next").onclick = () => openPattern(index+1);
  find("#back").onclick = () => {
    pause();
    find("#simulation").hidden = true;
    find("#catalogue").hidden = false;
    (cards[index].hidden ? search : cards[index]).focus();
  };
  const tabs = root.querySelectorAll(".hub-tabs button");
  tabs.forEach(tab => tab.onclick = () => {
    pause();
    tabs.forEach(button => {
      button.setAttribute("aria-pressed",button === tab);
      find("#"+button.getAttribute("aria-controls")).hidden = button !== tab;
    });
  });
  root.querySelectorAll("#library a").forEach(link => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });
})();
