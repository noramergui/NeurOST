// Deck « Fine-tuning de NeurOST » : méthode (notebook 03), expérience 1, études préliminaires (étiquetées).
// Les courbes sont lues dans runs/*.txt (copie de la sortie de la cellule d'entraînement).
// Construire : NODE_PATH=my_work/presentations/node_modules node my_work/presentations/entrainement/build_deck_entrainement.js
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/nora/.claude/skills/synced/004ee9c9-1243-4825-9f1e-64699851e149_0983cf1c-d147-48a5-a030-6966af4baac6/pptx/scripts/apply_theme.js");
const D = __dirname;
const SORTIE = D + "/NeurOST_fine_tuning.pptx";

// ---------- runs ----------
const lireRun = f => {
  const txt = fs.readFileSync(D + "/runs/" + f, "utf8");
  const ep = [...txt.matchAll(/époque\s+(\d+)\s+loss train ([\d.]+)\s+RMSE val ([\d.]+)/g)];
  const best = txt.match(/meilleure époque : (\d+), RMSE val ([\d.]+) cm \(avant : ([\d.]+) cm\)/);
  return { loss: ep.map(m => +m[2]), val: ep.map(m => +m[3]), bestEp: +best[1], bestVal: +best[2], avant: +best[3] };
};
const RUN = lireRun("run2_avec_dropout.txt");          // run affiché comme résultat principal
const RUN_SANS = lireRun("run1_sans_dropout.txt");     // run 1 : dropout coupé par erreur (TODO 4)
const RUN_PRINCIPAL_SANS_DROPOUT = false;              // passer à false quand le run corrigé remplace celui-ci
const RES = { testAvant: 12.52, testApres: 11.79, exAvant: 15.2, exApres: 13.7 };   // run 2 (cellules du notebook rejouées de zéro)
const RES_SANS = { testApres: 11.91 };                                              // run 1
const fr = v => v.toFixed(2).replace(".", ",");
// Étude des hyperparamètres (my_work/scripts/tester_hyperparametres.py) : 3 graines par réglage, 30 époques.
const HP = JSON.parse(fs.readFileSync(D + "/runs/hyperparametres.json", "utf8"));
const moy = a => a.reduce((x, y) => x + y, 0) / a.length;
const hp = nom => {              // moyenne sur les graines : meilleure RMSE val, RMSE à l'époque 30, époque du meilleur point
  const rs = HP.filter(r => r.nom === nom);
  const best = rs.map(r => Math.min(...r.rmse_val));
  return { best: moy(best), ep30: moy(rs.map(r => r.rmse_val[30])), ep1: moy(rs.map(r => r.rmse_val[1])),
           epBest: rs.map((r, i) => r.rmse_val.indexOf(best[i])), avant: rs[0].rmse_val[0] };
};

// ---------- thème et gabarits (identiques au deck 02) ----------
const THEME = { name: "Ocean NeurOST", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2631", lt1: "FFFFFF", dk2: "0B3954", lt2: "EEF3F6",
    accent1: "087E8B", accent2: "E07A1F", accent3: "0B3954", accent4: "8AA3B5", accent5: "C81D25", accent6: "5C6B73",
    hlink: "087E8B", folHlink: "5C6B73" } };
const HEX = { navy: "0B3954", teal: "087E8B", orange: "E07A1F", lt2: "EEF3F6", grey: "5C6B73", code: "0F2233", ref: "8AA3B5" };
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };
pres.title = "Fine-tuning de NeurOST sur les paires nadir → KaRIn";
const C = pres.SchemeColor;

pres.defineSlideMaster({ title: "TITRE", background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.9, fontSize: 42, bold: true, color: C.background1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.2, w: 11.7, h: 1.4, fontSize: 20, color: C.background2, valign: "top" }, text: "" } },
  ] });
pres.defineSlideMaster({ title: "CONTENU", background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 30, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: C.accent6 } });

const etape = (s, n, txt) => {
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: 1.3, w: 0.42, h: 0.42, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "pastille" });
  s.addText(String(n), { x: 0.6, y: 1.3, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(txt, { x: 1.15, y: 1.3, w: 11.5, h: 0.42, fontSize: 16, italic: true, color: C.accent6, valign: "middle", margin: 0, isTextBox: true });
};
const code = (s, txt, x, y, w, h, size = 12) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: HEX.code }, line: { color: HEX.code }, rectRadius: 0.08, objectName: "fond code" });
  s.addText(txt, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, fontFace: "Courier New", fontSize: size, color: "E6EDF3", valign: "top", margin: 0, isTextBox: true, objectName: "code" });
};
const puces = (s, items, x, y, w, h, size = 16) => s.addText(
  items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
  { x, y, w, h, fontSize: size, color: C.text1, valign: "top", paraSpaceAfter: 8, isTextBox: true, margin: 0 });
const stat = (s, val, lab, x, y, w, col = C.accent1) => {
  s.addText(val, { x, y, w, h: 0.75, fontSize: 40, bold: true, color: col, margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(lab, { x, y: y + 0.75, w, h: 0.5, fontSize: 13, color: C.accent6, margin: 0, valign: "top", isTextBox: true });
};
const optCourbe = (titre, couleurs, extra = {}) => Object.assign({
  chartColors: couleurs, lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 5,
  showTitle: true, title: titre, titleFontSize: 14, titleColor: HEX.navy, titleFontFace: "+mn-lt",
  showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.grey,
  catAxisLabelColor: HEX.grey, valAxisLabelColor: HEX.grey, catAxisLabelFontSize: 10, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  showCatAxisTitle: true, catAxisTitle: "époque", catAxisTitleFontSize: 11, catAxisTitleColor: HEX.grey, catAxisTitleFontFace: "+mn-lt",
  valGridLine: { color: "DDE4E9", size: 0.5 }, catGridLine: { style: "none" } }, extra);
// Étiquette en haut à droite : statut de la slide (préliminaire, abandonné...).
const tag = (s, txt, col) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.6, y: 0.06, w: 4.1, h: 0.32, fill: { color: col }, line: { color: col }, rectRadius: 0.08, objectName: "étiquette" });
  s.addText(txt, { x: 8.6, y: 0.06, w: 4.1, h: 0.32, fontSize: 11, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
};
const T_NB = "0B3954", T_PRE = "5C6B73", T_ABD = "C81D25", T_SST = "E07A1F";
const epoques = n => Array.from({ length: n }, (_, i) => String(i + 1));

// 1 — titre
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITRE", sectionTitle: "Introduction" });
s.addText("Fine-tuning de NeurOST sur les paires nadir → KaRIn", { placeholder: "title" });
s.addText("Méthode, études préliminaires et expérience 1 · Gulf Stream · novembre 2026", { placeholder: "body" });
s.addNotes("Suite du deck sur la construction des paires : ici on réentraîne NeurOST sur ces paires et on mesure le gain.");

// 2 — principe
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
s.addText("On ajuste NeurOST au lieu de repartir de zéro", { placeholder: "title" });
const boites = [
  ["Entrée", "trace nadir SWOT\nau jour 15 sur 30", C.text2],
  ["SimVP", "2,3 M de poids\nappris par NeurOST", C.accent1],
  ["Carte prédite", "128 × 128\npar jour", C.text2],
  ["Comparaison", "lue aux points KaRIn\n→ loss", C.accent2],
];
boites.forEach(([t, d, col], i) => {
  const x = 0.6 + i * 3.2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 2.6, h: 1.9, fill: { color: col }, line: { color: col }, rectRadius: 0.12, objectName: "bloc " + t });
  s.addText([{ text: t, options: { bold: true, fontSize: 20, breakLine: true } }, { text: d, options: { fontSize: 14 } }],
    { x: x + 0.15, y: 1.9, w: 2.3, h: 1.9, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.68, y: 2.6, w: 0.44, h: 0.5, fill: { color: C.accent4 }, line: { color: C.accent4 }, objectName: "flèche" });
});
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.2, w: 12.1, h: 1.0, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.12, objectName: "retour" });
s.addText("loss.backward() calcule dans quel sens bouger chaque poids ; opt.step() les bouge d'un petit pas. On répète par batch de 4 exemples, sur plusieurs époques.",
  { x: 0.9, y: 4.2, w: 11.5, h: 1.0, fontSize: 16, color: C.text2, valign: "middle", margin: 0, isTextBox: true });
puces(s, [
  "Poids de départ : NeurOST « SSH seule », entraîné sur 1 million d'exemples globaux.",
  "Données : 250 exemples train, 52 val, 96 test (feuille 23, découpage temporel avec trous).",
], 0.6, 5.55, 12.1, 1.3, 16);

// 2b — exemple d'entrée et de cible
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
s.addText("Le réseau voit une ligne et doit retrouver la bande", { placeholder: "title" });
s.addImage({ path: D + "/../figures/fig_grille.png", x: 0.6, y: 1.5, w: 9.2, h: 9.2 * 1040 / 2200, altText: "Feuille 24, passe 451 : image d'entrée nadir 128 par 128 à gauche, cible KaRIn moyennée par case à droite" });
stat(s, "0,7 %", "de la feuille remplie en entrée (119 cases sur 16 384)", 10.1, 1.9, 2.8);
stat(s, "1 909", "cases KaRIn à retrouver autour de la trace", 10.1, 3.5, 2.8, C.accent2);
s.addText("Passe 451 du 10/02/2024, feuille 24. Entrée et cible viennent du même passage, au même instant.", { x: 0.6, y: 6.15, w: 12.1, h: 0.6, fontSize: 14, color: C.accent6, margin: 0, valign: "top", isTextBox: true });

// P — le chemin parcouru
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
s.addText("Le chemin parcouru, et ce qui reste valable", { placeholder: "title" });
const cartesPlan = [
  ["1. Méthode", "notebook 03, feuille 23", ["loss lue aux points KaRIn, jour 15 seul", "BatchNorm figées, dropout actif", "on garde le meilleur point de validation"], "acquis", "087E8B"],
  ["2. Préliminaires", "réglages, 44 feuilles, SST", ["réglages : niveau stable, seule la vitesse change", "44 feuilles qui se chevauchent : redondant, abandonné", "SST : 9,3 → 5,4 cm, à refaire proprement"], "à reprendre", "5C6B73"],
  ["3. Expérience 1", "SSH seule, val/test feuille 23", ["A : feuille 23, B : pavage sans chevauchement", "réglages : peu d'effet sur le meilleur point", "retenu : B, lr 3e-5 · test 11,66 cm"], "terminée", "0B3954"],
  ["4. Ensuite", "", ["SST sur le pavage, même protocole", "comparer à DUACS sous la fauchée"], "à faire", "E07A1F"],
];
cartesPlan.forEach(([t, st, items, statut, col], i) => {
  const x = 0.6 + i * 3.05;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 2.85, h: 4.9, fill: { color: "EEF3F6" }, line: { color: col, width: 2 }, rectRadius: 0.1, objectName: "étape " + t });
  s.addText(t, { x: x + 0.2, y: 1.65, w: 2.45, h: 0.5, fontSize: 19, bold: true, color: col, margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(st, { x: x + 0.2, y: 2.15, w: 2.45, h: 0.35, fontSize: 12, italic: true, color: "5C6B73", margin: 0, isTextBox: true });
  puces(s, items, x + 0.2, 2.65, 2.45, 3.0, 13);
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.2, y: 5.8, w: 2.45, h: 0.4, fill: { color: col }, line: { color: col }, rectRadius: 0.08, objectName: "statut" });
  s.addText(statut, { x: x + 0.2, y: 5.8, w: 2.45, h: 0.4, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
});
s.addText("Étiquettes en haut à droite des slides : NOTEBOOK 03 = premier résultat · ÉTUDE PRÉLIMINAIRE = conclusions utiles, protocole à refaire · ABANDONNÉ = gardé pour expliquer un choix",
  { x: 0.6, y: 6.55, w: 12.1, h: 0.5, fontSize: 12, color: "5C6B73", margin: 0, isTextBox: true });

// 3 — loss
pres.addSection({ title: "Méthode" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
s.addText("La loss ne regarde que les points KaRIn", { placeholder: "title" });
etape(s, 1, "Mesurer l'erreur · torch_tracked_mse_interp de NeurOST, réduite au jour 15");
code(s, 'J = 15\n\ndef perte(pred, cible):\n    # pred  : (B, 30, 1, 128, 128)\n    # cible : (B, 30, 2134, 3)\n    return torch_tracked_mse_interp(\n        pred[:, J:J+1], cible[:, J:J+1])', 0.6, 1.95, 6.2, 2.9, 13);
puces(s, [
  "La carte est lue à chaque point KaRIn par interpolation bilinéaire, puis on fait la moyenne des écarts au carré.",
  "Seul le jour 15 a une cible : sur 30 jours, la loss serait divisée par 30 sans rien apporter.",
  "Hors fauchée, aucun point ne contraint la carte : elle change quand même (mêmes poids), mais sans contrôle.",
], 7.2, 1.95, 5.5, 3.6, 15);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.2, w: 6.2, h: 1.4, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.12, objectName: "conversion" });
s.addText([{ text: "RMSE ≈ √loss × 9,86 cm", options: { bold: true, fontSize: 22, color: C.text2, breakLine: true } },
  { text: "La loss est en SSH normalisée au carré (std_ssh = 0,0986 m).", options: { fontSize: 14, color: C.accent6 } }],
  { x: 0.9, y: 5.2, w: 5.7, h: 1.4, valign: "middle", margin: 0, isTextBox: true });

// 4 — BatchNorm
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
s.addText("Les BatchNorm doivent rester figées", { placeholder: "title" });
etape(s, 2, "Régler le mode des couches · 30 époques, lr = 3e-5, 3 graines par réglage");
const BNf = hp("BatchNorm figées (retenu)"), BNl = hp("BatchNorm libres");
s.addImage({ path: D + "/figures/graph_batchnorm.png", x: 0.6, y: 1.95, w: 6.6, h: 4.9, altText: "RMSE de validation par époque, BatchNorm libres et figées" });
puces(s, [
  "Une BatchNorm recentre les valeurs avec des statistiques. En entraînement, elle prend celles du batch courant.",
  "Nos batchs : 4 exemples, 29 jours vides sur 30. Rien à voir avec le million d'exemples d'origine.",
  `Libres : ${fr(BNl.ep1)} cm après la 1re époque, jamais mieux que ${fr(BNl.best)} cm. Figées : ${fr(BNf.ep1)} cm tout de suite, meilleure ${fr(BNf.best)} cm.`,
  "Même piège au chargement : un modèle neuf est en mode entraînement, d'où model.eval() juste après.",
], 7.6, 1.95, 5.1, 4.9, 15);

// 5 — boucle
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Méthode" });
s.addText("Quatre lignes font apprendre le réseau", { placeholder: "title" });
etape(s, 3, "Entraîner · Adam, lr = 3e-5, 30 époques, on garde la meilleure en validation");
code(s, 'for epoque in range(1, 31):\n    mode_entrainement(model)   # dropout actif, BatchNorm figées\n    for x, y in dl_train:\n        opt.zero_grad()            # 1. gradients à zéro\n        loss = perte(model(x), y)  # 2. prédire, mesurer\n        loss.backward()            # 3. gradients\n        opt.step()                 # 4. bouger les poids\n    rmse_val = rmse_cm(model, dl_val)\n    if rmse_val < meilleure_rmse:\n        meilleurs_poids = copy.deepcopy(model.state_dict())', 0.6, 1.95, 7.6, 4.1, 13);
puces(s, [
  "Chaque réglage (lr, batch, dropout, blocs entraînés) a été testé : études préliminaires, puis expérience 1.",
  "On garde les poids de la meilleure époque en validation, pas ceux de la dernière.",
  "Une époque prend environ 2 s sur une RTX 4090.",
], 8.6, 1.95, 4.1, 4.4, 15);

// 6 — courbes
pres.addSection({ title: "Premier résultat : feuille 23" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Premier résultat : feuille 23" });
s.addText(`Meilleur modèle à l'époque ${RUN.bestEp}, puis sur-apprentissage`, { placeholder: "title" });
tag(s, "NOTEBOOK 03 · feuille 23", T_NB);
etape(s, 4, RUN_PRINCIPAL_SANS_DROPOUT ? "Lire les courbes · run 1 (dropout désactivé par erreur, voir points de vigilance)" : "Lire les courbes · run 2, dropout actif, exécuté de zéro");
const n = RUN.loss.length;
s.addImage({ path: D + "/figures/graph_courbes.png", x: 0.6, y: 1.95, w: 12.1, h: 4.3, altText: "Loss d'entraînement et RMSE de validation par époque, run 2" });
s.addText(`La loss train baisse sans arrêt (${fr(RUN.loss[0])} → ${fr(RUN.loss[n - 1])}) : le réseau apprend ses 250 exemples par cœur. La validation, elle, est au plus bas à l'époque ${RUN.bestEp} (${fr(RUN.bestVal)} cm), puis remonte à ${fr(RUN.val[n - 1])} cm.`,
  { x: 0.6, y: 6.35, w: 12.1, h: 0.7, fontSize: 14, color: C.accent6, margin: 0, valign: "top", isTextBox: true });

// 7 — résultats
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Premier résultat : feuille 23" });
s.addText("Un gain de 0,7 cm en test, visible sous la fauchée", { placeholder: "title" });
tag(s, "NOTEBOOK 03 · feuille 23", T_NB);
etape(s, 5, "Mesurer · validation pour choisir, test une seule fois pour conclure");
stat(s, `${fr(RUN.avant)} → ${fr(RUN.bestVal)}`, "RMSE validation (cm), meilleure époque", 0.6, 1.95, 4.0);
stat(s, `${fr(RES.testAvant)} → ${fr(RES.testApres)}`, "RMSE test (cm), jamais utilisé pour un choix", 4.7, 1.95, 4.0, C.accent2);
stat(s, `${RES.exAvant.toFixed(1).replace(".", ",")} → ${RES.exApres.toFixed(1).replace(".", ",")}`, "RMSE sous la fauchée (cm), exemple val n° 10", 8.8, 1.95, 3.9, C.text2);
s.addImage({ path: D + "/figures/fauchee_run2.png", x: 1.15, y: 3.55, w: 11.0, h: 11.0 * 459 / 1800, altText: "Exemple de validation sous la fauchée : prédiction avant, prédiction après, vérité KaRIn et erreur après fine-tuning" });
s.addText("Sous la fauchée : prédiction avant, après, vérité KaRIn, erreur après. Le fine-tuning resserre le tourbillon froid ; les plus grosses erreurs restent le long du front et du tourbillon.",
  { x: 0.6, y: 6.35, w: 12.1, h: 0.7, fontSize: 14, color: C.accent6, margin: 0, valign: "top", isTextBox: true });

// 7a — hors fauchée
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Premier résultat : feuille 23" });
s.addText("Hors fauchée, la carte change sans aucun contrôle", { placeholder: "title" });
tag(s, "NOTEBOOK 03 · feuille 23", T_NB);
s.addImage({ path: D + "/figures/cartes_run2.png", x: 0.6, y: 1.45, w: 12.1, h: 12.1 * 459 / 1800, altText: "Exemple de validation : entrée nadir, prédiction complète avant et après fine-tuning, vérité KaRIn" });
puces(s, [
  "Les poids modifiés servent à toute la carte : la prédiction change aussi loin de la trace.",
  "Ici, deux taches bleues apparaissent de part et d'autre après fine-tuning (vers x = 10 et x = 85). Aucune mesure ne dit si elles sont réalistes.",
  "On ne peut donc rien affirmer sur la carte complète : seule la fauchée est évaluée.",
], 0.6, 4.75, 12.1, 2.1, 15);

// E — expérience 1
pres.addSection({ title: "Expérience 1" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Expérience 1" });
s.addText("Expérience 1 : quel jeu de données, quels réglages ?", { placeholder: "title" });
tag(s, "EXPÉRIENCE 1 · protocole", T_NB);
const thE = t => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } });
s.addTable([
  [thE(""), thE("A : feuille 23"), thE("B : pavage sans chevauchement")],
  ["entraînement", "1 feuille, 250 exemples, 250 passages", "8 feuilles (80°W–40°W, 30°N–45°N), 1 603 exemples, 946 passages"],
  ["pas par époque (batch 4)", "63", "401"],
  ["validation / test", "feuille 23 : 52 / 96", "feuille 23 : 52 / 96 (la même zone)"],
], { x: 0.6, y: 1.5, w: 12.1, colW: [2.9, 4.0, 5.2], fontSize: 14, fontFace: "Calibri", color: "1B2631",
     border: { type: "solid", pt: 0.5, color: "DDE4E9" }, rowH: 0.5, valign: "middle", margin: 0.08 });
puces(s, [
  "But : un jeu de données et un réglage qui fonctionnent, en SSH seule (la SST viendra après).",
  "Question 1 : que gagne-t-on à ajouter des données (946 passages au lieu de 250) ?",
  "Question 2 : les réglages comptent-ils, et faut-il les mêmes pour les deux jeux ?",
  "Évaluation sur la feuille 23 dans les deux cas : on compare deux entraînements sur la même question. Pas de fuite : découpage par dates.",
], 0.6, 3.75, 12.1, 3.2, 16);

s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Expérience 1" });
s.addText("Choisir les réglages sur la validation, tester une seule fois", { placeholder: "title" });
tag(s, "EXPÉRIENCE 1 · protocole", T_NB);
const phases = [
  ["1. Grille", "validation seulement", "A et B × 6 réglages × 3 graines :\nbase (lr 3e-5, batch 4, dropout, tout entraîné), lr 1e-4, lr 1e-5, batch 16, sans dropout, traducteur gelé.\nOn retient la meilleure validation moyenne."],
  ["2. Final", "test, une seule fois", "Réglage retenu de A et de B, appliqués aux deux jeux (comparaison croisée), 3 graines, test feuille 23."],
  ["3. Courbe", "effet des données", "B réduit à 10, 25, 50 et 100 % de ses passages (emboîtés), réglage de B, 3 graines, test feuille 23."],
];
phases.forEach(([t, st, d], i) => {
  const x = 0.6 + i * 4.15;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.5, w: 3.75, h: 3.3, fill: { color: "EEF3F6" }, line: { color: "EEF3F6" }, rectRadius: 0.1, objectName: "phase " + t });
  s.addText(t, { x: x + 0.25, y: 1.65, w: 3.3, h: 0.45, fontSize: 20, bold: true, color: "0B3954", margin: 0, isTextBox: true, fontFace: "Cambria" });
  s.addText(st, { x: x + 0.25, y: 2.1, w: 3.3, h: 0.35, fontSize: 13, italic: true, color: "087E8B", margin: 0, isTextBox: true });
  s.addText(d, { x: x + 0.25, y: 2.55, w: 3.3, h: 2.15, fontSize: 13, color: "1B2631", margin: 0, valign: "top", isTextBox: true });
  if (i < 2) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 3.78, y: 2.95, w: 0.34, h: 0.4, fill: { color: "8AA3B5" }, line: { color: "8AA3B5" }, objectName: "flèche" });
});
puces(s, [
  "Durée comptée en pas, pas en époques : 3 000 pas pour tous (48 époques sur A, 7,5 sur B), validation tous les 100 pas.",
  "On garde le meilleur point de validation (arrêt précoce). BatchNorm figées partout : ce n'est plus un réglage, c'est démontré.",
  "Si on choisissait en regardant le test, le chiffre final serait optimiste : le test ne sert qu'en phase 2 et 3.",
  "52 exemples de validation, c'est peu : un écart de quelques centièmes de cm entre réglages n'est pas significatif, d'où les 3 graines.",
], 0.6, 5.0, 12.1, 2.0, 13);
s.addNotes("Script : my_work/scripts/experience1.py (phases grille, final, courbe). Résultats : my_work/runs/experience1/*.json.");

// Résultats de l'expérience 1 (my_work/runs/experience1/*.json, copiés dans runs/experience1/)
const X1 = n => JSON.parse(fs.readFileSync(D + "/runs/experience1/" + n + ".json", "utf8"));
const G1 = X1("grille"), F1 = X1("final"), C1 = X1("courbe");
const testF = (jeu, de) => moy(F1.runs.filter(r => r.jeu === jeu && r.reglage_de === de).map(r => r.test));
const valF = (jeu, de) => moy(F1.runs.filter(r => r.jeu === jeu && r.reglage_de === de).map(r => r.meilleure_val));
const T_E1 = "087E8B";

s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Expérience 1" });
s.addText("Grille : les réglages changent la fin, pas le meilleur point", { placeholder: "title" });
tag(s, "EXPÉRIENCE 1 · grille", T_E1);
s.addImage({ path: D + "/figures/graph_exp1_grille.png", x: 0.6, y: 1.4, w: 12.1, h: 3.9, altText: "Pour chaque réglage, meilleure RMSE de validation et RMSE de validation à la fin des 3 000 pas, jeux A et B, 3 graines" });
puces(s, [
  "À gauche, le meilleur point : tous les réglages entre 12,0 et 12,1 cm, sauf le traducteur gelé (12,2-12,3). Les écarts de 0,02-0,05 cm sont du même ordre que l'écart entre graines : non significatifs.",
  "À droite, la fin des 3 000 pas : sur A, le modèle sur-apprend (jusqu'à 14,7 cm, pire qu'avant fine-tuning), sauf lr 1e-5 et traducteur gelé qui apprennent trop lentement pour ça. Sur B, tout reste entre 12,1 et 12,5 cm.",
  "Retenu par la règle (meilleure val moyenne) : base pour A (12,04), lr 1e-4 pour B (11,99). Avec des écarts aussi faibles, c'est presque un tirage.",
], 0.6, 5.4, 12.1, 1.75, 13);
s.addNotes("Phase grille : 2 jeux × 6 réglages × 3 graines = 36 entraînements de 3 000 pas, validation feuille 23 (52 exemples) tous les 100 pas.");

s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Expérience 1" });
s.addText("Plus de données : beaucoup plus stable, à peine meilleur", { placeholder: "title" });
tag(s, "EXPÉRIENCE 1 · final", T_E1);
s.addImage({ path: D + "/figures/graph_exp1_courbes.png", x: 0.6, y: 1.4, w: 6.4, h: 4.4, altText: "RMSE de validation au fil des pas, réglage de base, jeux A et B" });
const thR = t => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } });
s.addTable([
  [thR("test feuille 23 (cm)"), thR("réglage de A\n(lr 3e-5)"), thR("réglage de B\n(lr 1e-4)")],
  ["entraîné sur A", fr(testF("A", "A")), fr(testF("A", "B")) + " *"],
  ["entraîné sur B", fr(testF("B", "A")), fr(testF("B", "B"))],
], { x: 7.3, y: 1.5, w: 5.4, colW: [2.0, 1.7, 1.7], fontSize: 14, fontFace: "Calibri", color: "1B2631", align: "center",
     border: { type: "solid", pt: 0.5, color: "DDE4E9" }, rowH: 0.55, valign: "middle", margin: 0.06 });
s.addText("NeurOST d'origine : " + fr(F1.avant_test) + " cm · moyenne de 3 graines · * une graine à 12,28", { x: 7.3, y: 3.35, w: 5.4, h: 0.35, fontSize: 11, italic: true, color: "5C6B73", margin: 0, isTextBox: true });
puces(s, [
  "Fine-tuning : 12,52 → 11,71 cm (A) et 11,66 cm (B), soit −0,81 et −0,86 cm.",
  "B ne gagne que 0,05 cm de plus que A : c'est l'écart entre deux graines.",
  "Le vrai apport de B est la stabilité (courbe de gauche) : sans arrêt précoce, A remonte à 13,2 cm ; B reste à 12,1 cm.",
  "Les réglages de A et de B donnent le même test sur B : un seul réglage suffit.",
], 7.3, 3.8, 5.4, 3.2, 13);

s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Expérience 1" });
s.addText("Courbe d'apprentissage : on est déjà au plateau", { placeholder: "title" });
tag(s, "EXPÉRIENCE 1 · courbe", T_E1);
s.addImage({ path: D + "/figures/graph_exp1_donnees.png", x: 0.6, y: 1.4, w: 6.4, h: 4.4, altText: "RMSE de test feuille 23 selon le nombre de passages d'entraînement du jeu B, avec le point du jeu A" });
puces(s, [
  "×10 sur les passages (95 → 946) : 11,78 → 11,68 cm, soit 0,1 cm. Les bandes des graines se recouvrent.",
  "95 passages du pavage valent déjà à peu près les 250 de la feuille 23.",
  "Interprétation : en SSH seule, ce n'est pas le nombre d'exemples qui limite, c'est l'information dans l'entrée. Une trace nadir 1D ne dit pas tout du champ 2D sous la fauchée.",
  "C'est cohérent avec l'étude SST : ajouter une information (la SST) faisait gagner 4 cm, là où les données en font gagner 0,1.",
], 7.3, 1.5, 5.4, 4.4, 14);
s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 6.0, w: 12.1, h: 1.0, fill: { color: "EEF3F6" }, line: { color: "EEF3F6" }, rectRadius: 0.08, objectName: "conclusion" });
s.addText([
  { text: "Retenu pour la suite : ", options: { bold: true, color: "0B3954" } },
  { text: "jeu B (pavage), lr 3e-5, batch 4, dropout actif, BatchNorm figées, tout entraîné, arrêt précoce sur la validation. Test feuille 23 : " + fr(testF("B", "A")) + " cm. lr 3e-5 plutôt que 1e-4 : même résultat, et 1e-4 a été instable sur A." },
], { x: 0.8, y: 6.05, w: 11.7, h: 0.9, fontSize: 14, color: "1B2631", margin: 0, valign: "middle", isTextBox: true });

// H — hyperparamètres
const sousTitre = (s, txt) => s.addText(txt, { x: 0.6, y: 1.3, w: 12.1, h: 0.42, fontSize: 16, italic: true, color: C.accent6, valign: "middle", margin: 0, isTextBox: true });
const LR = ["lr = 1e-4", "lr = 3e-5 (retenu)", "lr = 1e-5"].map(hp);
const BA = ["batch 4 (retenu)", "batch 8", "batch 16"].map(hp);
const DRa = hp("dropout actif (retenu)"), DRs = hp("sans dropout");
const GEL = ["tout entraîné (retenu)", "encodeur gelé", "traducteur gelé"].map(hp);
const AVANT = LR[0].avant;
// Seuil de cases nadir (my_work/scripts/tester_seuil_nadir.py) : 44 feuilles, 2 500 pas, 3 graines par seuil.
const SN = JSON.parse(fs.readFileSync(D + "/runs/seuil_nadir.json", "utf8"));
const SNr = seuil => SN.runs.filter(r => r.seuil === seuil);
const SNm = (seuil, cle) => moy(SNr(seuil).map(r => r.meilleur[cle]));
pres.addSection({ title: "Préliminaire : réglages (feuille 23)" });

// H1 — tableau récapitulatif
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : réglages (feuille 23)" });
s.addText("D'où vient chaque réglage", { placeholder: "title" });
tag(s, "ÉTUDE PRÉLIMINAIRE · feuille 23, 30 époques", T_PRE);
sousTitre(s, "Feuille 23, 30 époques, 3 graines par réglage · on change une seule chose à la fois · RMSE val avant : " + fr(AVANT) + " cm");
const th = t => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } });
const cel = (t, col) => ({ text: t, options: { bold: true, color: col } });
const lignes = [
  [th("Réglage"), th("Valeur"), th("Origine"), th("Ce que montre le test (meilleure RMSE val)")],
  ["BatchNorm", "figées", cel("testé", HEX.teal), `libres : ${fr(BNl.best)} cm contre ${fr(BNf.best)} cm, et 17,7 cm après 1 époque`],
  ["lr (Adam)", "3e-5", cel("testé", HEX.teal), `1e-4 / 3e-5 / 1e-5 : ${fr(LR[0].best)} / ${fr(LR[1].best)} / ${fr(LR[2].best)} cm ; seule la vitesse change`],
  ["taille de batch", "4", cel("testé", HEX.teal), `4 / 8 / 16 : ${fr(BA[0].best)} / ${fr(BA[1].best)} / ${fr(BA[2].best)} cm, aucune différence`],
  ["dropout, drop_path", "0,2 / 0,15", cel("NeurOST + testé", HEX.teal), `sans : même meilleur point (${fr(DRs.best)} cm), mais ${fr(DRs.ep30)} cm à l'époque 30`],
  ["blocs entraînés", "tous", cel("testé", HEX.teal), `traducteur gelé : ${fr(GEL[2].best)} cm avec 0,3 % des poids`],
  ["nb d'époques", "meilleure en val", cel("lu sur les courbes", HEX.teal), "meilleur point entre les époques 4 et 9 avec le réglage retenu"],
  ["optimiseur", "Adam", cel("NeurOST, non testé", HEX.orange), "—"],
  ["seuil nadir (train)", "≥ 75 cases", cel("testé, 44 feuilles", HEX.teal), `1 à 120 cases : ${fr(SNm(1, "longues"))} à ${fr(SNm(120, "longues"))} cm sur les traces longues, aucun effet`],
];
s.addTable(lignes, { x: 0.6, y: 1.95, w: 12.1, colW: [2.0, 1.6, 2.6, 5.9], fontSize: 12, fontFace: "Calibri", color: "1B2631",
  border: { type: "solid", pt: 0.5, color: "DDE4E9" }, fill: { color: "FFFFFF" }, rowH: 0.42, valign: "middle", margin: 0.06 });
s.addText("Avec l'arrêt sur la meilleure validation, presque tous les réglages atteignent ~12,0 cm. Ils diffèrent surtout par la vitesse à laquelle ils se dégradent ensuite.",
  { x: 0.6, y: 6.15, w: 12.1, h: 0.7, fontSize: 14, color: C.accent6, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Chaque courbe est la moyenne de 3 graines (0, 1, 2) ; la graine change l'ordre des batchs et le tirage du dropout. Les réglages non testés sont repris de NeurOST ou imposés par la construction du jeu de données. Le calcul GPU n'est pas parfaitement déterministe : deux runs à même graine diffèrent de quelques centièmes de cm.");

// H2 — lr
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : réglages (feuille 23)" });
s.addText("Le taux d'apprentissage règle la vitesse, pas le niveau", { placeholder: "title" });
tag(s, "ÉTUDE PRÉLIMINAIRE · feuille 23, 30 époques", T_PRE);
sousTitre(s, "Adam, batch 4 · lr = 1e-4, 3e-5 et 1e-5 · moyenne de 3 graines, bande = min-max");
s.addImage({ path: D + "/figures/graph_hp_lr.png", x: 0.6, y: 1.95, w: 6.6, h: 4.9, altText: "RMSE de validation par époque pour trois taux d'apprentissage" });
puces(s, [
  `1e-4 : meilleur point ${fr(LR[0].best)} cm dès l'époque ${Math.min(...LR[0].epBest)}–${Math.max(...LR[0].epBest)}, puis ${fr(LR[0].ep30)} cm à l'époque 30. Il faut s'arrêter au bon moment.`,
  `3e-5 (retenu) : ${fr(LR[1].best)} cm vers l'époque ${Math.min(...LR[1].epBest)}–${Math.max(...LR[1].epBest)}, ${fr(LR[1].ep30)} cm à la fin.`,
  `1e-5 : ${fr(LR[2].best)} cm vers l'époque 15, et ${fr(LR[2].ep30)} cm encore à la fin : le plus stable.`,
  "3e-5 est un compromis : rapide sans être trop sensible au moment d'arrêt. 1e-5 serait un choix aussi défendable.",
], 7.6, 1.95, 5.1, 4.9, 15);

// H3 — batch
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : réglages (feuille 23)" });
s.addText("La taille de batch ne change presque rien", { placeholder: "title" });
tag(s, "ÉTUDE PRÉLIMINAIRE · feuille 23, 30 époques", T_PRE);
sousTitre(s, "lr = 3e-5 · batch de 4, 8 et 16 exemples · moyenne de 3 graines");
s.addImage({ path: D + "/figures/graph_hp_batch.png", x: 0.6, y: 1.95, w: 6.6, h: 4.9, altText: "RMSE de validation par époque pour trois tailles de batch" });
puces(s, [
  `Meilleur point : ${fr(BA[0].best)} / ${fr(BA[1].best)} / ${fr(BA[2].best)} cm pour 4 / 8 / 16.`,
  "Un batch plus gros fait moins de pas par époque (63, 32, 16) : il se comporte comme un lr plus petit, plus lent et plus stable.",
  "On garde 4 : le meilleur point arrive le plus tôt (époques 4 à 9), mais 8 ou 16 conviendraient aussi.",
], 7.6, 1.95, 5.1, 4.9, 15);

// H4 — dropout
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : réglages (feuille 23)" });
s.addText("Le dropout freine le sur-apprentissage", { placeholder: "title" });
tag(s, "ÉTUDE PRÉLIMINAIRE · feuille 23, 30 époques", T_PRE);
sousTitre(s, "Dropout et drop_path de NeurOST (0,2 et 0,15) actifs ou éteints · moyenne de 3 graines");
s.addImage({ path: D + "/figures/graph_hp_dropout.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "RMSE de validation par époque, avec et sans dropout" });
stat(s, `${fr(DRa.ep30)} / ${fr(DRs.ep30)}`, "RMSE val à l'époque 30 (cm), avec / sans", 8.4, 2.0, 4.4);
stat(s, `${fr(DRa.best)} / ${fr(DRs.best)}`, "meilleure RMSE val (cm), avec / sans", 8.4, 3.5, 4.4, C.text2);
stat(s, `${fr(RES.testApres)} / ${fr(RES_SANS.testApres)}`, "RMSE test (cm), run 2 / run 1 du notebook", 8.4, 5.0, 4.4, C.accent2);
s.addNotes("Le dropout éteint au hasard une partie des neurones à chaque batch : le réseau ne peut pas s'appuyer sur un détail précis d'un exemple pour le mémoriser. Le meilleur point est presque le même ; ce qui change, c'est la vitesse à laquelle le modèle se dégrade ensuite. Le run 1 du notebook avait le dropout coupé par erreur (un « ; » à la place d'un « if ») : c'est ce qui a lancé cette comparaison.");

// H5 — gel
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : réglages (feuille 23)" });
s.addText("0,3 % des poids suffisent pour 84 % du gain", { placeholder: "title" });
tag(s, "ÉTUDE PRÉLIMINAIRE · feuille 23, 30 époques", T_PRE);
sousTitre(s, "Geler un bloc = ne plus l'entraîner · encodeur 1 896 poids, traducteur 2,3 M, décodeur 5 913");
s.addImage({ path: D + "/figures/graph_hp_gel.png", x: 0.6, y: 1.95, w: 6.6, h: 4.9, altText: "RMSE de validation par époque : tout entraîné, encodeur gelé, traducteur gelé" });
puces(s, [
  `Encodeur gelé : ${fr(GEL[1].best)} cm, comme tout entraîné (${fr(GEL[0].best)} cm). Il ne pèse que 0,08 % des poids.`,
  `Traducteur gelé, seuls encodeur et décodeur apprennent (7 800 poids) : ${fr(GEL[2].best)} cm. Gain de ${fr(AVANT - GEL[2].best)} cm sur ${fr(AVANT - GEL[0].best)}.`,
  `Et pas de sur-apprentissage : ${fr(GEL[2].ep30)} cm à l'époque 30, toujours en baisse.`,
  "Le gros du gain est donc une recalibration de l'entrée et de la sortie, pas une nouvelle façon de combiner les jours.",
], 7.6, 1.95, 5.1, 4.9, 15);

// 7c — toutes les feuilles : courbe
const HIST = JSON.parse(fs.readFileSync(D + "/runs/runs_toutes_feuilles_historique.json", "utf8"));
const LOG_TF = fs.readFileSync(D + "/runs/log_entrainement_toutes_feuilles.txt", "utf8");
const avantTF = +LOG_TF.match(/RMSE val avant fine-tuning : ([\d.]+) cm/)[1];
const bestTF = LOG_TF.match(/meilleur pas : (\d+) \(époque ([\d.]+)\), RMSE val ([\d.]+) cm/);
const testTF = [...LOG_TF.matchAll(/TEST (.+?)\s+: toutes feuilles ([\d.]+) cm \| feuille 23 \((\d+) ex\.\) ([\d.]+) cm/g)]
  .map(m => ({ nom: m[1].trim(), tout: +m[2], f23: +m[4] }));
pres.addSection({ title: "Abandonné : 44 feuilles" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Abandonné : 44 feuilles" });
s.addText("Sur 44 feuilles, tout le gain arrive en 500 pas", { placeholder: "title" });
tag(s, "ABANDONNÉ · 44 feuilles qui se chevauchent", T_ABD);
etape(s, 6, "Étendre · 10 360 exemples d'entraînement (676 passages), validation tous les 500 pas, mêmes réglages");
const pasLab = HIST.map(h => String(h.pas));
s.addImage({ path: D + "/figures/graph_toutes_feuilles.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "RMSE de validation sur 44 feuilles en fonction des pas d'apprentissage" });
stat(s, `${fr(avantTF)} → ${fr(+bestTF[3])}`, "RMSE validation (cm), avant → meilleur point", 8.4, 2.0, 4.4);
stat(s, `${fr(HIST[0].rmse_val)} cm`, "dès 500 pas, soit 1/5 d'époque", 8.4, 3.5, 4.4, C.text2);
s.addText("Ensuite, plus rien ne bouge pendant 10 000 pas : ni gain, ni sur-apprentissage. Le réseau ne s'adapte qu'une fois, très vite.",
  { x: 8.4, y: 5.0, w: 4.4, h: 1.6, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
s.addNotes("Une époque fait maintenant 2 590 pas (contre 63 sur la feuille 23 seule), d'où une validation tous les 500 pas au lieu de chaque époque. La validation sur toutes les feuilles part de 10,66 cm, plus bas que les 13,24 cm de la feuille 23 : les feuilles du bord sont plus calmes que le cœur du Gulf Stream.");

// 7d — toutes les feuilles : test
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Abandonné : 44 feuilles" });
s.addText("Entraîner sur une seule feuille suffit presque", { placeholder: "title" });
tag(s, "ABANDONNÉ · 44 feuilles qui se chevauchent", T_ABD);
etape(s, 7, "Tester · trois modèles sur le même test (4 048 exemples, 264 passages)");
s.addImage({ path: D + "/figures/graph_test.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "RMSE de test des trois modèles, sur 44 feuilles et sur la feuille 23" });
puces(s, [
  `Sur les 44 feuilles : ${fr(testTF[0].tout)} → ${fr(testTF[2].tout)} cm. Le modèle de la feuille 23 seule fait déjà ${fr(testTF[1].tout)} cm.`,
  `Sur la feuille 23 : ${fr(testTF[1].f23)} cm dans les deux cas. 2,7 fois plus de passages n'apportent rien.`,
  "Le fine-tuning améliore 43 feuilles sur 44 (gain médian 0,83 cm). Exception : la feuille 39, au nord-ouest, avec seulement 11 exemples de test.",
  "Hypothèse : le réseau apprend surtout à lire notre entrée inhabituelle (une trace, un seul jour), pas l'océan du Gulf Stream.",
], 8.4, 1.95, 4.4, 4.9, 14);

// 7e — gain par feuille
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Abandonné : 44 feuilles" });
s.addText("Le fine-tuning aide sur 43 feuilles sur 44", { placeholder: "title" });
tag(s, "ABANDONNÉ · 44 feuilles qui se chevauchent", T_ABD);
s.addImage({ path: D + "/figures/gain_par_feuille.png", x: 0.6, y: 1.35, w: 6.8, h: 6.8 * 1200 / 1480, altText: "Carte du gain de RMSE en test par feuille, du modèle fine-tuné sur les 44 feuilles par rapport à NeurOST d'origine" });
puces(s, [
  "Gain de RMSE en test, NeurOST d'origine moins fine-tuné 44 feuilles, au centre de chaque feuille.",
  "Gains les plus forts à l'ouest et au sud-ouest : 1,3 à 1,7 cm.",
  "Cœur de la boîte Gulf Stream : 0,7 à 0,9 cm, alors que l'erreur y est la plus forte.",
  "Seule exception : la feuille 39 au nord-ouest (−0,3 cm), avec seulement 11 exemples de test.",
], 7.8, 1.6, 5.0, 5.0, 15);

// 7f — pavage sans chevauchement
const PAV = JSON.parse(fs.readFileSync(D + "/runs/pavage_resultats.json", "utf8"));
const pavT = k => moy(PAV.runs_pavage.map(r => r.test[k]));
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Abandonné : 44 feuilles" });
s.addText("Sans chevauchement, 6 fois moins d'exemples, même résultat", { placeholder: "title" });
tag(s, "PRÉLIMINAIRE · pourquoi on garde le pavage", T_PRE);
s.addImage({ path: D + "/../figures/carte_pavage_GS.png", x: 0.6, y: 1.35, w: 7.0, h: 7.0 * 1480 / 2200, altText: "Carte des 8 feuilles du pavage sans chevauchement sur la boîte 80°W-40°W, 30°N-45°N, avec les 44 feuilles NeurOST en gris" });
s.addTable([
  [{ text: "RMSE test (cm)", options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } },
   { text: "test pavé", options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } },
   { text: "test 44 f.", options: { bold: true, color: "FFFFFF", fill: { color: HEX.navy } } }],
  ["NeurOST d'origine", fr(PAV.origine.pavage), fr(PAV.origine["44 feuilles"])],
  ["fine-tuné 44 feuilles", fr(PAV["fine-tuné 44 feuilles"].pavage), fr(PAV["fine-tuné 44 feuilles"]["44 feuilles"])],
  [{ text: "fine-tuné pavage", options: { bold: true } }, { text: fr(pavT("pavage")), options: { bold: true } }, { text: fr(pavT("44 feuilles")), options: { bold: true } }],
], { x: 7.9, y: 1.5, w: 4.9, colW: [2.3, 1.3, 1.3], fontSize: 13, fontFace: "Calibri", color: "1B2631",
     border: { type: "solid", pt: 0.5, color: "DDE4E9" }, rowH: 0.4, valign: "middle", margin: 0.06 });
puces(s, [
  "Pavage : 8 feuilles de 960 km sur 80°W–40°W, 30°N–45°N ; chaque mesure va à une seule feuille.",
  "Train : 1 603 exemples (946 passages) contre 10 360 (676 passages) pour les 44 feuilles.",
  "Même RMSE sur les deux tests : la redondance ne change rien. Seuls les passages comptent, et même 40 % de passages en plus n'apportent presque rien.",
], 7.9, 3.35, 4.9, 3.6, 13);
s.addNotes("Fine-tuné pavage : moyenne de 3 graines (écart entre graines de 0,01 à 0,05 cm). Fine-tuné 44 feuilles : un seul run. Le test pavé et le test 44 feuilles ne contiennent pas les mêmes exemples, mais le découpage temporel est le même : aucun passage de test n'a servi à l'entraînement, quel que soit le jeu.");

// H6 — seuil de cases nadir
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Abandonné : 44 feuilles" });
s.addText("Le seuil de cases nadir ne change rien sur nos exemples", { placeholder: "title" });
tag(s, "ABANDONNÉ · 44 feuilles qui se chevauchent", T_ABD);
sousTitre(s, "44 feuilles · on ne change que le seuil de l'entraînement · même validation pour tous · 2 500 pas, 3 graines");
s.addImage({ path: D + "/figures/graph_seuil_nadir.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "Meilleure RMSE de validation selon le seuil de cases nadir, traces longues et traces courtes" });
puces(s, [
  `Seuil 1 → 120 : de ${SNr(1)[0].n_train.toLocaleString("fr-FR")} à ${SNr(120)[0].n_train.toLocaleString("fr-FR")} exemples d'entraînement, mais de ${SNr(1)[0].n_passages} à ${SNr(120)[0].n_passages} passages seulement.`,
  `Traces longues (notre validation) : ${fr(SNm(1, "longues"))} à ${fr(SNm(120, "longues"))} cm, dans le bruit entre graines. Avant : ${fr(SN.avant.longues)} cm.`,
  `Traces courtes : ${fr(SNm(1, "courtes"))} cm en les gardant toutes, ${fr(SNm(120, "courtes"))} cm au seuil 120. Les voir à l'entraînement aide un peu à les reconstruire.`,
  "On garde 75 : pas de perte sur les traces longues, et seulement 0,04 cm sur les courtes par rapport à tout garder.",
], 8.4, 1.95, 4.4, 4.9, 14);
s.addNotes("Monter le seuil retire surtout des exemples où la trace coupe un coin de feuille. Le passage, lui, reste présent sur les feuilles voisines : le nombre de passages baisse peu (742 à 636). On teste donc surtout la qualité des exemples, pas la diversité des passages. Toutes les validations sont faites sur les mêmes 2 765 exemples (2 112 traces longues, 653 courtes). Le meilleur point arrive souvent au pas 2 000 ou 2 500 : un entraînement plus long gagnerait peut-être encore quelques centièmes, de la même façon pour tous les seuils.");

// S — SSH + SST
const lireSST = m => {
  const txt = fs.readFileSync(D + "/runs/log_entrainement_sst_" + m + ".txt", "utf8");
  const t = {};
  for (const x of txt.matchAll(/TEST (.+?)\s+: \d+ ex\. ([\d.]+) cm/g)) t[x[1].trim()] = +x[2];
  return { test: t, avant: +txt.match(/RMSE val avant fine-tuning : ([\d.]+)/)[1],
           best: +txt.match(/meilleur pas : \d+ \(époque [\d.]+\), RMSE val ([\d.]+)/)[1] };
};
const SST = { tous: lireSST("tous"), passe: lireSST("passe"), j15: lireSST("j15") };
const sshFT = SST.tous.test["SSH seule, fine-tuné 44 feuilles"], sshO = SST.tous.test["SSH seule, NeurOST d'origine"];
const ftS = m => SST[m].test[`SSH + SST ${m}, fine-tuné`], orS = m => SST[m].test[`SSH + SST ${m}, NeurOST d'origine`];
pres.addSection({ title: "Préliminaire : SST (44 feuilles)" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : SST (44 feuilles)" });
s.addText("Ajouter la SST divise presque l'erreur par deux", { placeholder: "title" });
tag(s, "PRÉLIMINAIRE · 44 feuilles, à refaire", T_SST);
etape(s, 8, "Ajouter une information · NeurOST SSH + SST (2 encodeurs), SST MUR sur la feuille, 3 époques, même test de 4 048 exemples");
s.addImage({ path: D + "/figures/graph_sst_test.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "RMSE de test des modèles SSH + SST selon les jours de SST donnés, avant et après fine-tuning" });
stat(s, `${fr(sshFT)} → ${fr(ftS("tous"))}`, "RMSE test (cm), SSH seule fine-tunée → SSH + SST fine-tuné", 8.4, 2.0, 4.4);
puces(s, [
  `Même sans fine-tuning, SSH + SST (${fr(orS("tous"))} cm) bat déjà la SSH seule fine-tunée.`,
  `Le fine-tuning gagne ${fr(orS("tous") - ftS("tous"))} cm avec la SST, contre ${fr(sshO - sshFT)} cm sans : la SST donne au réseau de quoi apprendre.`,
  "La SST montre les fronts et les tourbillons hors de la trace : exactement l'information qui manquait.",
], 8.4, 3.4, 4.4, 3.5, 14);
s.addNotes("Les quatre modèles sont testés sur exactement les mêmes 4 048 exemples de test (dont la fenêtre de 30 jours a de la SST, c'est-à-dire tous). Le gain SST est positif sur les 44 feuilles, de 0,65 à 5,57 cm (médiane 3,92 cm) par rapport à la SSH seule fine-tunée.");

s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Préliminaire : SST (44 feuilles)" });
s.addText("Quels jours de SST donner au réseau ?", { placeholder: "title" });
tag(s, "PRÉLIMINAIRE · 44 feuilles, à refaire", T_SST);
sousTitre(s, "tous = les 30 jours (comme NeurOST) · passe = jours 0 à 15, rien après le passage · j15 = le jour du passage seul");
s.addImage({ path: D + "/figures/graph_sst_courbes.png", x: 0.6, y: 1.95, w: 7.4, h: 4.9, altText: "RMSE de validation en fonction des pas pour les trois choix de jours de SST" });
puces(s, [
  `Test fine-tuné : tous ${fr(ftS("tous"))} cm, passe ${fr(ftS("passe"))} cm, j15 ${fr(ftS("j15"))} cm. Plus de jours, mieux c'est.`,
  "« tous » utilise la SST des 14 jours après le passage : valable pour une réanalyse, pas en temps réel. « passe » est le choix honnête pour du temps réel.",
  `j15 sans fine-tuning est pire que la SSH seule (${fr(orS("j15"))} cm) : NeurOST a appris avec 30 jours de SST, un seul jour le perturbe. Le fine-tuning corrige.`,
  "Les courbes baissent encore à la fin des 3 époques : un entraînement plus long gagnerait sans doute un peu.",
], 8.4, 1.95, 4.4, 4.9, 14);

// 8 — vigilance
pres.addSection({ title: "Suite" });
s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Suite" });
s.addText("Points de vigilance relevés en chemin", { placeholder: "title" });
const pts = [
  ["BatchNorm figées", `Libres, la validation passe de 13,2 à ${fr(BNl.ep1)} cm dès la 1re époque. On les remet en mode évaluation à chaque époque.`, true],
  ["model.eval() au chargement", "Un modèle neuf est en mode entraînement : un simple appel de test modifiait déjà les BatchNorm et faussait la RMSE de départ.", true],
  ["Loss sur le jour 15", "La loss NeurOST moyenne les 30 jours : avec 29 jours vides, elle serait divisée par 30. On la restreint au jour 15.", true],
  RUN_PRINCIPAL_SANS_DROPOUT
    ? ["Dropout coupé (run 1)", "Un « ; » à la place d'un « if » mettait tout le modèle en évaluation, dropout compris. Corrigé, le run est à relancer.", false]
    : ["État du notebook", "Relancer seulement la boucle repartait du modèle déjà entraîné. Pour tout changement d'entraînement : Restart + Run All.", false],
];
pts.forEach(([t, d, ok], i) => {
  const x = 0.6 + (i % 2) * 6.15, y = 1.6 + Math.floor(i / 2) * 2.6;
  const col = ok ? C.accent1 : C.accent2;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 2.35, fill: { color: C.background2 }, line: { color: C.background2 }, rectRadius: 0.12, objectName: "carte " + t });
  s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: y + 0.3, w: 0.42, h: 0.42, fill: { color: col }, line: { color: col }, objectName: "pastille" });
  s.addText(ok ? "✓" : "!", { x: x + 0.3, y: y + 0.3, w: 0.42, h: 0.42, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.9, y: y + 0.28, w: 4.8, h: 0.46, fontSize: 20, bold: true, color: C.text2, margin: 0, valign: "middle", isTextBox: true });
  s.addText(d, { x: x + 0.3, y: y + 0.9, w: 5.35, h: 1.3, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
});
s.addText("✓ réglé    ! à reprendre ou limite connue", { x: 0.6, y: 6.85, w: 8, h: 0.35, fontSize: 12, color: C.accent6, margin: 0, isTextBox: true });

// 9 — suite
s = pres.addSlide({ masterName: "TITRE", sectionTitle: "Suite" });
s.addText("Prochaines étapes et questions", { x: 0.8, y: 0.6, w: 11.7, h: 0.9, fontSize: 34, bold: true, color: C.background1, margin: 0, isTextBox: true, fontFace: "Cambria" });
s.addText("À faire", { x: 0.8, y: 1.8, w: 5.6, h: 0.5, fontSize: 20, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText([
  { text: "Expérience 1 faite : jeu B, lr 3e-5, batch 4 (test 11,66 cm)", options: { bullet: true, breakLine: true } },
  { text: "Précalculer la SST sur les feuilles du jeu retenu, refaire SSH + SST avec le même protocole", options: { bullet: true, breakLine: true } },
  { text: "Comparer à DUACS sous la fauchée, sur le même test", options: { bullet: true } },
], { x: 0.8, y: 2.4, w: 5.6, h: 3.8, fontSize: 17, color: C.background1, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true });
s.addText("À discuter", { x: 7.0, y: 1.8, w: 5.6, h: 0.5, fontSize: 20, bold: true, color: C.accent2, margin: 0, isTextBox: true });
s.addText([
  { text: "En SSH seule, la limite est l'information en entrée : ni plus d'exemples, ni les réglages n'y changent grand-chose.", options: { bullet: true, breakLine: true } },
  { text: "La SST l'a montré (9,3 → 5,4 cm sur les 44 feuilles). Pour du temps réel, SST des jours 0 à 15 seulement ?", options: { bullet: true, breakLine: true } },
  { text: "Ajouter les autres altimètres sur 30 jours, comme NeurOST d'origine ?", options: { bullet: true } },
], { x: 7.0, y: 2.4, w: 5.6, h: 4.2, fontSize: 17, color: C.background1, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true });

(async () => {
  await pres.writeFile({ fileName: SORTIE });
  await applyTheme(SORTIE, THEME);
  console.log("écrit", SORTIE);
})();
