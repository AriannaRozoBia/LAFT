import os
import sys
import glob
import requests
import json
import base64
import re
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv
from google.cloud import documentai_v1beta3 as documentai
from pathlib import Path
from pypdf import PdfReader, PdfWriter

# === Nuevo: para selector de archivo ===
try:
    import tkinter as tk
    from tkinter import filedialog
    TK_AVAILABLE = True
except Exception:
    TK_AVAILABLE = False


# -------------------------------
# Utilidad: dividir PDF en partes
# -------------------------------
def dividir_pdf_en_partes(ruta_pdf, paginas_por_parte=10, carpeta_salida="tmp_divididos"):
    ruta_pdf = Path(ruta_pdf)
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)

    reader = PdfReader(str(ruta_pdf))
    total_paginas = len(reader.pages)

    if total_paginas <= paginas_por_parte:
        return [ruta_pdf]  # No dividir

    rutas_generadas = []
    for i in range(0, total_paginas, paginas_por_parte):
        writer = PdfWriter()
        for j in range(i, min(i + paginas_por_parte, total_paginas)):
            writer.add_page(reader.pages[j])

        nombre_salida = carpeta_salida / f"{ruta_pdf.stem}_parte_{i//paginas_por_parte + 1}.pdf"
        with open(nombre_salida, "wb") as salida_pdf:
            writer.write(salida_pdf)

        rutas_generadas.append(nombre_salida)

    return rutas_generadas


# -------------------------------
# Cargar variables de entorno
# -------------------------------
load_dotenv()
PROJECT_ID = os.getenv("PROJECT_ID")
LOCATION = os.getenv("LOCATION")
PROCESSOR_RUT = os.getenv("PROCESSOR_RUT")
PROCESSOR_CAMARA = os.getenv("PROCESSOR_CAMARA")
CLASSIFIER_ID = os.getenv("CLASSIFIER_ID")
CREDENTIALS_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
INFORMA_USER = os.getenv("INFORMA_USER")
INFORMA_PASSWORD = os.getenv("INFORMA_PASSWORD")
CHATGPT_API_KEY = os.getenv("CHATGPT_API_KEY")
CHATGPT_URL = os.getenv("CHATGPT_URL", "https://api.openai.com/v1/chat/completions")

if CREDENTIALS_PATH:
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = CREDENTIALS_PATH


# ---------------------------------
# Procesar archivo con Document AI
# ---------------------------------
def procesar_documento(file_path, processor_id):
    client = documentai.DocumentProcessorServiceClient()
    name = f"projects/{PROJECT_ID}/locations/{LOCATION}/processors/{processor_id}"
    with open(file_path, "rb") as file:
        file_content = file.read()
    mime_type = "application/pdf" if str(file_path).lower().endswith(".pdf") else "image/jpeg"
    document = documentai.Document(
        content=base64.b64encode(file_content).decode("utf-8"),
        mime_type=mime_type
    )
    request = documentai.ProcessRequest(name=name, inline_document=document)
    result = client.process_document(request=request)
    return result.document


# -------------------------------
# Normalizaciones
# -------------------------------
def normalizar_identificacion(texto):
    return re.sub(r"[^0-9]", "", texto.strip())

def normalizar_num_documento(numero: str) -> str:
    s = numero.strip()
    # Quitar etiquetas comunes de numeración
    s = re.sub(r'\b(No\.?|N°|#)\b', ' ', s, flags=re.IGNORECASE)
    # ¿Es pasaporte?
    patron_pasaporte = r'\b(pasaporte|p\.?\s*p\.?|pp|pa|pas)\b'
    m = re.search(patron_pasaporte, s, flags=re.IGNORECASE)
    if m:
        # Tomar todo lo que viene después de la etiqueta de pasaporte
        after = s[m.end():]
        # Extraer y unir todos los trozos alfanuméricos (remueve puntos/espacios/guiones)
        tokens = re.findall(r'[A-Za-z0-9]+', after)
        if tokens:
            return ''.join(tokens).upper()
        # Respaldo: último bloque alfanumérico del string completo
        tokens_all = re.findall(r'[A-Za-z0-9]+', s)
        return tokens_all[-1].upper() if tokens_all else ""
    # Si no es pasaporte: dejar solo dígitos y quitar ceros a la izquierda
    digits = re.sub(r'\D', '', s)
    return digits.lstrip('0')


# -------------------------------
# Clasificar documento (RUT/Cámara)
# -------------------------------
def extraer_info_principal(doc):
    texto = (doc.text or "").lower()
    return "RUT" if "formulario del registro unico tributario" in texto else "CAMARA"


# -------------------------------
# Extraer NIT, fecha y documentos
# -------------------------------
def extraer_datos(doc):
    nit, fecha, documentos = "", "", []
    for ent in getattr(doc, "entities", []):
        tipo_entidad = (ent.type_ or "").lower()
        if "nit" in tipo_entidad:
            nit = normalizar_identificacion(ent.mention_text or "")
        elif tipo_entidad == "expedicion" and not fecha:
            try:
                fecha = ent.normalized_value.datetime_value.strftime("%d-%m-%Y %H:%M:%S")
            except Exception:
                fecha = (ent.mention_text or "").strip()
        elif "documento" in tipo_entidad:
            if ent.mention_text:
                documentos.append(ent.mention_text.strip())
    return nit, fecha, documentos


# -------------------------------
# Evaluar vigencia con ChatGPT
# -------------------------------
def evaluar_vigencia_con_chatgpt(fecha_texto):
    hoy = f"{datetime.today().day} de {datetime.today().strftime('%B')} de {datetime.today().year}"
    prompt = f"""
Actúa como un asistente legal experto en análisis de documentos oficiales en Colombia.

Tu tarea es evaluar si una fecha de expedición sigue vigente con respecto al día de hoy.

📌 Importante:
- Hoy es **{hoy}**.
- Las fechas pueden venir en distintos formatos. Si la fecha es ambigua (por ejemplo, 03/07/2025), **interpreta siempre en el sentido más lógico, y más favorable para el proceso** (por ejemplo, como 3 de julio y no 7 de marzo).
- Si la fecha puede entenderse de una forma que la deje dentro de los últimos 30 días, asume esa interpretación.

📏 Reglas de decisión:
- Si la fecha de expedición es menor o igual a 60 días antes de hoy, responde: **Vigente**
- Si es más antigua, responde: **Vencido**
- Si no puedes convertirla de ninguna forma razonable, responde: **Error fecha**

Fecha a evaluar: "{fecha_texto}"

❗ Solo responde una palabra exacta: Vigente, Vencido o Error fecha.
"""
    headers = {"Authorization": f"Bearer {CHATGPT_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": prompt}]}
    try:
        res = requests.post(CHATGPT_URL, headers=headers, json=payload, timeout=60)
        respuesta = res.json()
        decision = respuesta["choices"][0]["message"]["content"].strip()
        print(f"📥 Estado del documento: {decision}")
        return decision
    except Exception:
        return "Error fecha"


# ------------------------------------------
# Evaluación contextual de riesgo con ChatGPT
# ------------------------------------------
def evaluar_chatgpt_contextual(nota, actividad, estado):
    if not any([(nota or "").strip(), (actividad or "").strip(), (estado or "").strip()]):
        return "Necesitamos EEFF Firmados"

    prompt = f"""
Tu tarea es clasificar a una empresa con las reglas que te estoy dando: 

🧾 Formato de respuesta obligatorio:
Responde únicamente con una de las siguientes frases exactas, sin agregar ninguna explicación, detalle o texto adicional:
Aprobado
Aprobada con póliza
Necesitamos EEFF Firmados

Variables: 
- DESESTADO: "{estado}"
- DESC_FORMATO_LOCAL (actividad económica): "{actividad}"
- TEXTO_NOTA: "{nota}"

⚠️ Importante:
- La Regla 1 tiene prioridad absoluta. Si se cumple cualquier condición de la Regla 1 (por ejemplo, reorganización, liquidación, alto riesgo o actividad restringida), debes clasificar **Aprobada con póliza** y detenerte inmediatamente, sin evaluar las demás reglas.
- Solo si NO aplica la Regla 1, evalúa la Regla 2.
- Si tampoco aplica la Regla 2, clasifica como Aprobado.

1. Aprobada con póliza
   Clasificar como “Aprobada con póliza” si se cumple al menos uno de los siguientes criterios:

    a) Riesgo declarado:
    - Clasifica como “Aprobada con póliza” **solo si el texto completo del campo TEXTO_NOTA contiene exactamente la frase “ALTO RIESGO”**, con esas dos palabras una junto a la otra, separadas solo por un espacio o un punto.
    - No clasifiques como “Aprobada con póliza” si el texto contiene cualquier otra combinación como:
        “RIESGO MEDIO ALTO”, “RIESGO MEDIO BAJO”, “RIESGO CASI NULO”, “RIESGO CONTROLADO”, “RIESGO MODERADO”, “RIESGO MITIGADO” o “SE ACONSEJA LA CONSECUCIÓN DE GARANTÍA REAL”.
    - Si el texto contiene “MEDIO” o “BAJO” junto a “RIESGO”, incluso si también aparece “ALTO”, debes considerarlo como **NO ALTO RIESGO**.
    - Si hay ambigüedad o mezcla de expresiones (por ejemplo, “RIESGO MEDIO ALTO” o “RIESGO ALTO MODERADO”), clasifica como **Aprobado**, no como “Aprobada con póliza”.
    - Solo cuando “ALTO RIESGO” aparece de forma literal e independiente (sin otras palabras entre “ALTO” y “RIESGO”), clasifica como “Aprobada con póliza”.

   b) Actividad económica (DESC_FORMATO_LOCAL):
        Se debe analizar la actividad económica y entender si hace parte de la lista:
      - Alcantarillados, alumbrado público.
      - Centros penitenciarios.
      - Instalaciones militares.
      - Centros geriátricos.
      - Centros educativos públicos o privados.
      - Acueductos o entidades que, por ley, no pueden ser objeto de suspensión del servicio eléctrico. 

   c) Estado jurídico (DESESTADO) restrictivo:
      - En estado de reorganización, liquidación, reestructuración, concordato o cancelación.
      - Cualquier otra condición que limite la capacidad de contratar.

2. Necesitamos EEFF Firmados
   Clasificar como “Necesitamos EEFF Firmados” si se cumple al menos uno de estos criterios:
   - Observaciones en TEXTO_NOTA como: nota suspendida, sugerencia de prudencia financiera, indicación de que no es posible pronunciarse en materia de crédito, o ausencia de mención sobre tipo de riesgo.

3. Aprobado
   En todos los demás casos, clasificar como Aprobado.
"""

    headers = {
        "Authorization": f"Bearer {CHATGPT_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {"model": "gpt-4", "messages": [{"role": "user", "content": prompt}]}

    try:
        res = requests.post(CHATGPT_URL, headers=headers, json=payload, timeout=60)
        respuesta = res.json()
        decision = respuesta["choices"][0]["message"]["content"].strip()

        # Retornar solo la decisión final, sin prints
        return decision

    except Exception as e:
        print("❌ Error en la llamada a ChatGPT:", e)
        return "Error GPT"


# ---------------------------------
# Consulta a INFORMA - Riesgo
# ---------------------------------
def consultar_riesgo(nit):
    url = "https://www.informacolombia.com/apiseiya/generalaccess/empresas/obtenerProducto/"
    headers = {
        "inf-col-credentials": json.dumps({"user": INFORMA_USER, "password": INFORMA_PASSWORD}),
        "Content-Type": "application/json"
    }
    payload = {
        "nit": nit,
        "codigoProducto": "IF-01",
        "informeJson": {"habilitar": True, "codificarBase64": False},
        "informeXml": {"habilitar": False},
        "informePdf": {"habilitar": False}
    }
    try:
        res = requests.post(url, headers=headers, json=payload, timeout=60)
        res.raise_for_status()
        return res.json()
    except Exception:
        return {}


# ---------------------------------
# Helpers de extracción de riesgo
# ---------------------------------
def obtener_valor(data, claves=[], fallback=""):
    try:
        for clave in claves:
            if isinstance(data, dict):
                data = data.get(clave, fallback)
            elif isinstance(data, list):
                data = data[0] if data else fallback
            else:
                return fallback
        if isinstance(data, (str, int, float)):
            return str(data).strip()
        return fallback
    except Exception:
        return fallback


def extraer_info_riesgo(riesgo):
    informe = riesgo.get("informeJson", {}) or {}

    def seleccionar_principal(inf):
        actividades_root = (inf.get("ACTIVIDADES") or {})
        candidatos = []

        def as_int_flag(v):
            if v is None:
                return 0
            s = str(v).strip().lower()
            return 1 if s in {"1", "true", "sí", "si", "yes"} else 0

        def push(a, actual_block=0):
            if not isinstance(a, dict):
                return
            desc = a.get("DESC_FORMATO_LOCAL") or a.get("DESC") or a.get("TEXTO") or ""
            candidatos.append({
                "desc": (desc or "").strip(),
                "code": a.get("CODIGO"),
                "principal": as_int_flag(a.get("PRINCIPAL")),
                "actual": as_int_flag(actual_block),
                "secundaria": as_int_flag(a.get("SECUNDARIA")),
            })

        def procesar_bloque(bloque):
            if not isinstance(bloque, dict):
                return
            actual_block = as_int_flag(bloque.get("ACTUAL"))
            act = bloque.get("ACTIVIDAD")
            if isinstance(act, list):
                for a in act:
                    push(a, actual_block)
            elif isinstance(act, dict):
                push(act, actual_block)

        if isinstance(actividades_root, list):
            for nodo in actividades_root:
                if isinstance(nodo, dict):
                    codigo = nodo.get("CODIGO")
                    if isinstance(codigo, list):
                        for bloque in codigo:
                            procesar_bloque(bloque)
                    elif isinstance(codigo, dict):
                        procesar_bloque(codigo)
                    texto_node = nodo.get("TEXTO")
                    if isinstance(texto_node, list):
                        for t in texto_node:
                            if isinstance(t, dict):
                                procesar_bloque(t)
                    elif isinstance(texto_node, dict):
                        procesar_bloque(texto_node)
        elif isinstance(actividades_root, dict):
            codigo = actividades_root.get("CODIGO")
            if isinstance(codigo, list):
                for bloque in codigo:
                    procesar_bloque(bloque)
            elif isinstance(codigo, dict):
                procesar_bloque(codigo)

            texto_node = actividades_root.get("TEXTO")
            if isinstance(texto_node, list):
                for t in texto_node:
                    if isinstance(t, dict):
                        procesar_bloque(t)
            elif isinstance(texto_node, dict):
                procesar_bloque(texto_node)

        if not candidatos and isinstance(actividades_root, dict):
            act_directa = actividades_root.get("ACTIVIDAD")
            if isinstance(act_directa, list):
                for a in act_directa:
                    push(a, actividades_root.get("ACTUAL", 0))
            elif isinstance(act_directa, dict):
                push(act_directa, actividades_root.get("ACTUAL", 0))

        if candidatos:
            candidatos.sort(key=lambda c: (c["principal"], c["actual"], 1 - c["secundaria"]), reverse=True)
            elegido = candidatos[0]
            return elegido["desc"], elegido.get("code")
        return "", None

    try:
        desc_local, _code = seleccionar_principal(informe)
    except Exception:
        desc_local = ""

    nota = obtener_valor(informe, ["EVALUACION", "TEXTO_NOTA"])
    estado = obtener_valor(informe, ["ESTADOEMPRESA", "DESESTADO"])
    return (nota or "").strip(), (desc_local or "").strip(), (estado or "").strip()


# ---------------------------------
# Consulta a INFORMA - LAFT
# ---------------------------------
def consultar_laft(identificacion):
    url = "https://www.informacolombia.com/apiseiya/generalaccess/laft/consultaLaft"
    headers = {
        "inf-col-credentials": json.dumps({"user": INFORMA_USER, "password": INFORMA_PASSWORD}),
        "Content-Type": "application/json"
    }
    payload = {"identificacion": identificacion, "monitoreo": "N"}

    try:
        res = requests.post(url, headers=headers, json=payload, timeout=60)
        res.raise_for_status()
        data = res.json()

        # Filtrar si solo devuelve INCIDENTES JUDICIALES
        lista_ilicitos = data.get("laftResponse", {}).get("listaIlicitos", [])
        if lista_ilicitos:
            solo_incidentes = all(
                (item.get("lista", "") or "").strip().upper() == "INCIDENTES JUDICIALES"
                for item in lista_ilicitos
            )
            if solo_incidentes:
                data.setdefault("laftResponse", {}).setdefault("resumenRespuesta", {})
                data["laftResponse"]["resumenRespuesta"]["alerta"] = "NO"
                data["laftResponse"]["resumenRespuesta"]["numeroOcurrencias"] = "0"

        return data

    except Exception:
        return {}


def evaluar_laft(alerta):
    return "Revisar con legal" if (alerta or "").strip().lower() == "si" else "Aprobado"


# ---------------------------------------------------
# NUEVO: Procesar un único archivo seleccionado
# ---------------------------------------------------
def procesar_archivo_unico(ruta_archivo):
    resultados = []

    if not ruta_archivo or not os.path.exists(ruta_archivo):
        print("❌ Ruta inválida o archivo no existe.")
        return

    print(f"Procesando: {ruta_archivo}")

    partes_pdf = [ruta_archivo]
    if ruta_archivo.lower().endswith(".pdf"):
        partes_pdf = dividir_pdf_en_partes(ruta_archivo)  # divide si es necesario

    for parte in partes_pdf:
        # Antes: primero clasificaba y luego escogía RUT o CAMARA
        # Ahora: directamente procesamos con el processor de Cámara
        doc_detalle = procesar_documento(str(parte), PROCESSOR_CAMARA)

        nit, fecha, numeros_doc = extraer_datos(doc_detalle)
        nit_normalizado = normalizar_identificacion(nit)
        print(f"🆔 NIT detectado: {nit_normalizado}")

        estado_doc = evaluar_vigencia_con_chatgpt(fecha)
        if (estado_doc or "").lower() != "vigente":
            resultados.append({
                "NIT": nit_normalizado,
                "Documento": os.path.basename(str(parte)),
                "Fecha Expedición": fecha,
                "Estado Documento": "❌ Fuera de fecha"
            })
            continue

        riesgo = consultar_riesgo(nit_normalizado)
        if not riesgo or not isinstance(riesgo, dict) or "informeJson" not in riesgo:
            nota, desc_local, estado = "", "", ""
        else:
            nota, desc_local, estado = extraer_info_riesgo(riesgo)

        decision_riesgo = evaluar_chatgpt_contextual(nota, desc_local, estado)

        base_empresa = {
            "NIT": nit_normalizado,
            "Documento": os.path.basename(str(parte)),
            "Fecha Expedición": fecha,
            "Estado Documento": "✅ Vigente",
            "TEXTO_NOTA": nota,
            "DESC_FORMATO_LOCAL": desc_local,
            "DESESTADO": estado,
            "Riesgo Comercial": decision_riesgo
        }

        # Normalizamos y quitamos duplicados manteniendo orden
        identificaciones = [nit_normalizado] + [normalizar_num_documento(doc) for doc in (numeros_doc or [])]
        identificaciones_unicas = list(dict.fromkeys(identificaciones))

        for identificacion in identificaciones_unicas:
            laft = consultar_laft(identificacion)
            try:
                alerta = laft["laftResponse"]["resumenRespuesta"].get("alerta", "")
                ocurrencias = laft["laftResponse"]["resumenRespuesta"].get("numeroOcurrencias", "")
            except Exception:
                alerta, ocurrencias = "", ""
            decision_laft = evaluar_laft(alerta)
            fila = base_empresa.copy()
            fila.update({
                "Número Documento": identificacion,
                "Alerta": alerta,
                "Número Ocurrencias": ocurrencias,
                "LAFT": decision_laft
            })
            resultados.append(fila)

    # Guardar resultados
    df = pd.DataFrame(resultados)
    df.to_excel("resultado_final.xlsx", index=False)
    print("\n✅ Archivo generado: resultado_final.xlsx")

    # Resumen final en terminal
    if not df.empty and "Riesgo Comercial" in df.columns:
        riesgo_global = df["Riesgo Comercial"].dropna().iloc[0] if not df["Riesgo Comercial"].dropna().empty else "Sin datos"
    else:
        riesgo_global = "Sin datos"

    if not df.empty and "LAFT" in df.columns:
        if (df["LAFT"] == "Revisar con legal").any():
            laft_global = "Revisión de legal"
        else:
            laft_global = "Aprobado"
    else:
        laft_global = "Sin datos"

    print(f"\n📊 Resultado final:")
    print(f"Riesgo comercial: {riesgo_global}")
    print(f"LAFT: {laft_global}")

# ---------------------------------------------------
# MAIN
# ---------------------------------------------------
if __name__ == "__main__":
    fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"🗓️ Inicio de ejecución: {fecha_actual}")

    # Guardar en archivo de log
    try:
        with open("log_proceso.txt", "a", encoding="utf-8") as f:
            f.write(f"\n🗓️ Inicio de ejecución: {fecha_actual}\n")
    except Exception:
        pass

    ruta_seleccionada = None

    # 1) Si se pasó la ruta por argumento, úsala
    if len(sys.argv) >= 2:
        ruta_seleccionada = sys.argv[1]
    else:
        # 2) Buscar dentro de la carpeta "archivo"
        carpeta_archivo = Path("archivo")
        if carpeta_archivo.exists() and carpeta_archivo.is_dir():
            # Buscar primer PDF o imagen
            patrones = ["*.pdf", "*.jpg", "*.jpeg", "*.png"]
            archivos_encontrados = []
            for patron in patrones:
                archivos_encontrados.extend(carpeta_archivo.glob(patron))
            if archivos_encontrados:
                ruta_seleccionada = str(archivos_encontrados[0])
        else:
            print("❌ La carpeta 'archivo' no existe.")
            sys.exit(1)

    if not ruta_seleccionada:
        print("❌ No se encontró ningún archivo en la carpeta 'archivo'.")
        sys.exit(1)

    print(f"📄 Archivo seleccionado: {ruta_seleccionada}")
    procesar_archivo_unico(ruta_seleccionada)
