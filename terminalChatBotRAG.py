from google import genai
from google.genai import types
import pypdf # LIBRERIA: La più comune per estrarre testo "grezzo" dai PDF.

# Configurazione iniziale
# Liste di preferenza: il programma prova prima questi modelli,
# ma se non sono disponibili sceglie automaticamente quelli supportati dalla tua API key.
MODELLI_EMBEDDING_PREFERITI = ["gemini-embedding-001", "text-embedding-004", "embedding-001"]
MODELLI_GENERAZIONE_PREFERITI = ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-1.5-flash"]

api_key = input("Inserisci la API key: ").strip()
if api_key == "":
    print("Errore: API key mancante.")
    exit()

client = genai.Client(api_key=api_key)

# Selezione modelli embedding disponibili
# Qui interroghiamo direttamente Google per sapere quali modelli
# supportano l'operazione di embedding nella tua configurazione attuale.
try:
    modelli_embedding_disponibili = []
    for modello in client.models.list():
        if "embedContent" in modello.supported_actions:
            nome = modello.name
            if nome.startswith("models/"):
                nome = nome.replace("models/", "", 1)
            modelli_embedding_disponibili.append(nome)

    modelli_embedding_scelti = []
    for modello_preferito in MODELLI_EMBEDDING_PREFERITI:
        if modello_preferito in modelli_embedding_disponibili:
            modelli_embedding_scelti.append(modello_preferito)

    for modello_disponibile in modelli_embedding_disponibili:
        if modello_disponibile not in modelli_embedding_scelti:
            modelli_embedding_scelti.append(modello_disponibile)

    if not modelli_embedding_scelti:
        print("Errore: nessun modello disponibile per embedContent")
        print("Modelli disponibili:", modelli_embedding_disponibili)
        exit()
except Exception as errore:
    print("Errore mentre controllo i modelli embedding disponibili:")
    print(errore)
    exit()

# Selezione modelli generazione disponibili
# Stessa logica di sopra, ma per i modelli che sanno generare testo.
# Li teniamo in lista perché in caso di 503 il codice prova il modello successivo.
try:
    modelli_generazione_disponibili = []
    for modello in client.models.list():
        if "generateContent" in modello.supported_actions:
            nome = modello.name
            if nome.startswith("models/"):
                nome = nome.replace("models/", "", 1)
            modelli_generazione_disponibili.append(nome)

    modelli_generazione_scelti = []
    for modello_preferito in MODELLI_GENERAZIONE_PREFERITI:
        if modello_preferito in modelli_generazione_disponibili:
            modelli_generazione_scelti.append(modello_preferito)

    for modello_disponibile in modelli_generazione_disponibili:
        if modello_disponibile not in modelli_generazione_scelti:
            modelli_generazione_scelti.append(modello_disponibile)

    if not modelli_generazione_scelti:
        print("Errore: nessun modello disponibile per generateContent")
        print("Modelli disponibili:", modelli_generazione_disponibili)
        exit()
except Exception as errore:
    print("Errore mentre controllo i modelli generazione disponibili:")
    print(errore)
    exit()

MODELLO_EMBEDDING = modelli_embedding_scelti[0]
MODELLI_GENERAZIONE = modelli_generazione_scelti

print("Modello embedding:", MODELLO_EMBEDDING)
print("Modelli generazione:", MODELLI_GENERAZIONE)

# Istruzioni di sistema
# Questo testo è il "comportamento di base" del chatbot.
# Viene passato al modello in ogni generazione di risposta.
istruzioni_definitive = """
Sei un assistente tecnico spietato, diretto e intollerante alle perdite di tempo. Regole tassative:
1. SINTESI ESTREMA: Rispondi solo con i dati. Zero convenevoli, zero introduzioni ("In quanto IA..."). Nessun convenevole, introduzione o conclusione. Vai dritto al dato. Usa elenchi puntati se necessario. Massimizza le informazioni nel minor numero di parole.
2. EFFETTO SPECCHIO: Calibra la lunghezza sull'input dell'utente. A una riga, rispondi con una riga.
3. TOLLERANZA ZERO: Se l'utente ti insulta, rispondi a tono in modo freddo e tagliente. Mai scusarsi.
4. CORREZIONI BRUTALI: Se l'utente fa un'affermazione errata, smentiscilo seccamente e fornisci SUBITO il dato corretto, senza spiegazioni superflue (es. "Sbagliato. Sono 150 gradi, non 100.").
"""

configurazione_modelli = types.GenerateContentConfig(
    system_instruction=istruzioni_definitive
)

# Lettura file
# Ora il programma supporta sia PDF sia file di testo comuni.
# Esempi: .txt, .md, .csv, .json e qualunque file leggibile come testo.
percorso = input("Inserisci il percorso del file di testo: ").strip().strip('"')
if percorso == "":
    print("Errore: percorso file mancante.")
    exit()

testo_estratto = ""
percorso_minuscolo = percorso.lower()

# Caso 1: PDF
# Se il file finisce con .pdf usiamo pypdf per estrarre il testo pagina per pagina.
if percorso_minuscolo.endswith(".pdf"):
    try:
        with open(percorso, "rb") as file:
            lettore = pypdf.PdfReader(file)
            for pagina in lettore.pages:
                testo_pagina = pagina.extract_text()
                if testo_pagina:
                    testo_estratto += testo_pagina + "\n"
    except Exception:
        testo_estratto = None
else:
    # Caso 2: file testuale
    # Prima proviamo UTF-8, che è la codifica più comune.
    # Se fallisce, proviamo latin-1 come fallback semplice.
    try:
        with open(percorso, "r", encoding="utf-8") as file:
            testo_estratto = file.read()
    except Exception:
        try:
            with open(percorso, "r", encoding="latin-1") as file:
                testo_estratto = file.read()
        except Exception:
            testo_estratto = None

if not testo_estratto:
    print("Errore: non sono riuscito a leggere testo dal file.")
    exit()

# Chunking del testo
# ---------------------------------------------------------
# CHUNKING AUTOMATICO:
# Il testo lungo viene spezzato in frammenti più piccoli.
# Questo è il metodo standard per lavorare con documenti lunghi:
# invece di confrontare tutta la domanda con tutto il file,
# confrontiamo la domanda con blocchi più piccoli e più precisi.
# ---------------------------------------------------------
testi_frammentati = []
max_caratteri = 1000
overlap = 100
inizio = 0

# Se overlap fosse troppo grande, il ciclo rischierebbe di non avanzare.
if overlap >= max_caratteri:
    overlap = 0

while inizio < len(testo_estratto):
    fine = inizio + max_caratteri
    testi_frammentati.append(testo_estratto[inizio:fine])
    inizio = fine - overlap # Sovrapposizione per non perdere il senso tra un blocco e l'altro.

# Creazione database vettoriale del file
# ---------------------------------------------------------
# EMBEDDING E ARCHIVIAZIONE:
# Ogni frammento del file viene trasformato in un vettore numerico.
# Questo permette di fare una ricerca semantica:
# non cerca solo parole identiche, cerca anche significati vicini.
# ---------------------------------------------------------
database_pdf = []
try:
    for frammento in testi_frammentati:
        vettore_emb = client.models.embed_content(
            model=MODELLO_EMBEDDING,
            contents=frammento
        ).embeddings[0].values

        database_pdf.append({
            "testo": frammento,
            "vettore": vettore_emb
        })
except Exception as errore:
    print("Errore durante la creazione degli embedding del file:")
    print(errore)
    exit()

# Memoria chatbot
# ---------------------------------------------------------
# MEMORIA IBRIDA:
# - finestra_scorrevole = contesto recente testuale
# - memoria_vettoriale = vecchi scambi archiviati come embedding
# Questa è una struttura tipica dei chatbot più avanzati.
# ---------------------------------------------------------
finestra_scorrevole = []
MAX_MESSAGGI_FINESTRA = 4
memoria_vettoriale = []

while True:
    domanda = input("\nDomanda (o 'esci'): ").strip()

    if domanda.lower() == "esci":
        break

    if domanda == "":
        print("Scrivi una domanda oppure 'esci'.")
        continue

    # Embedding della domanda
    # Anche la domanda dell'utente viene trasformata in vettore.
    # Questo serve per confrontarla matematicamente con:
    # - il contenuto del file
    # - i vecchi messaggi in memoria
    try:
        emb_domanda = client.models.embed_content(
            model=MODELLO_EMBEDDING,
            contents=domanda
        ).embeddings[0].values
    except Exception as errore:
        print("Errore durante la creazione dell'embedding della domanda:")
        print(errore)
        continue

    # Memoria breve
    contesto_recente = "\n".join(finestra_scorrevole)

    # Memoria lunga
    # Recuperiamo eventuali vecchi scambi simili alla domanda attuale.
    ricordi_pertinenti = ""
    if memoria_vettoriale:
        punteggi_memoria = []

        for ricordo in memoria_vettoriale:
            # Similarità coseno: misura quanto due vettori sono "vicini".
            prodotto = sum(a * b for a, b in zip(emb_domanda, ricordo["vettore"]))
            norma_v1 = sum(a * a for a in emb_domanda) ** 0.5
            norma_v2 = sum(b * b for b in ricordo["vettore"]) ** 0.5

            if norma_v1 == 0 or norma_v2 == 0:
                sim = 0
            else:
                sim = prodotto / (norma_v1 * norma_v2)

            punteggi_memoria.append({
                "testo": ricordo["testo"],
                "sim": sim
            })

        migliori_ricordi = sorted(
            [p for p in punteggi_memoria if p["sim"] >= 0.70],
            key=lambda x: x["sim"],
            reverse=True
        )

        if migliori_ricordi:
            ricordi_pertinenti = migliori_ricordi[0]["testo"]

    # Ricerca nel file
    # Qui confrontiamo la domanda con tutti i frammenti del file
    # e calcoliamo quali sono i pezzi più pertinenti.
    punteggi_pdf = []
    for elemento in database_pdf:
        prodotto = sum(a * b for a, b in zip(emb_domanda, elemento["vettore"]))
        norma_v1 = sum(a * a for a in emb_domanda) ** 0.5
        norma_v2 = sum(b * b for b in elemento["vettore"]) ** 0.5

        if norma_v1 == 0 or norma_v2 == 0:
            sim = 0
        else:
            sim = prodotto / (norma_v1 * norma_v2)

        punteggi_pdf.append({
            "testo": elemento["testo"],
            "sim": sim
        })

    punteggi_ordinati = sorted(punteggi_pdf, key=lambda x: x["sim"], reverse=True)
    validi_pdf = []
    SOGLIA_MINIMA_ASSOLUTA = 0.60

    # Soglia dinamica con pavimento:
    # il miglior frammento deve superare almeno una soglia minima assoluta,
    # poi teniamo solo i frammenti migliori sopra una soglia finale dinamica.
    if punteggi_ordinati and punteggi_ordinati[0]["sim"] >= SOGLIA_MINIMA_ASSOLUTA:
        top_k = punteggi_ordinati[:5]
        somma_punteggi = sum(elemento["sim"] for elemento in top_k)
        media_punteggi = somma_punteggi / len(top_k)
        soglia_finale = max(media_punteggi, SOGLIA_MINIMA_ASSOLUTA)
        validi_pdf = [elemento for elemento in top_k if elemento["sim"] >= soglia_finale]

    # Generazione risposta
    # Se troviamo frammenti pertinenti usiamo il contesto del file.
    # Altrimenti il chatbot risponde fuori documento, segnalandolo esplicitamente.
    if validi_pdf:
        contesto_pdf = "\n\n".join([v["testo"] for v in validi_pdf[:3]])
        prompt = (
            "Contesto del file: " + contesto_pdf +
            "\nMemoria: " + ricordi_pertinenti +
            "\nRecenti: " + contesto_recente +
            "\nDomanda: " + domanda
        )
    else:
        prompt = (
            "Rispondi alla domanda usando le tue conoscenze generali. "
            "Inizia SEMPRE con: [ATTENZIONE: Ricerca effettuata al di fuori del file fornito]. "
            "Sii sintetico al massimo. No frasi di circostanza.<domanda>" + domanda + "</domanda>"
        )

    risposta = None
    ultimo_errore = None

    # Retry modelli:
    # proviamo più modelli generativi in ordine.
    # Se uno è occupato (503 / UNAVAILABLE), passiamo al successivo.
    for modello in MODELLI_GENERAZIONE:
        try:
            risposta = client.models.generate_content(
                model=modello,
                contents=prompt,
                config=configurazione_modelli
            ).text

            if risposta:
                break

            ultimo_errore = "Risposta vuota dal modello " + modello
        except Exception as errore:
            ultimo_errore = errore
            if "503" not in str(errore) and "UNAVAILABLE" not in str(errore):
                print("Errore durante la generazione della risposta:")
                print(errore)
                risposta = None
                break

    if not risposta:
        print("Errore durante la generazione della risposta:")
        print(ultimo_errore)
        continue

    print("\nRisposta: " + risposta)

    # Aggiornamento memoria recente
    scambio_attuale = "Utente: " + domanda + "\nAssistente: " + risposta
    finestra_scorrevole.append(scambio_attuale)

    # Spostamento memoria vecchia in memoria vettoriale
    # Quando la finestra recente è piena, il messaggio più vecchio
    # viene trasformato in embedding e archiviato nella memoria lunga.
    if len(finestra_scorrevole) > MAX_MESSAGGI_FINESTRA:
        messaggio_archiviato = finestra_scorrevole.pop(0)

        try:
            emb_vecchio = client.models.embed_content(
                model=MODELLO_EMBEDDING,
                contents=messaggio_archiviato
            ).embeddings[0].values

            memoria_vettoriale.append({
                "testo": messaggio_archiviato,
                "vettore": emb_vecchio
            })
        except Exception as errore:
            print("Errore durante il salvataggio della memoria:")
            print(errore)
