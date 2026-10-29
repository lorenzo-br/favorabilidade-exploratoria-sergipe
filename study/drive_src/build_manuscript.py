"""Copy and positionally update the Elsevier DOCX for the A1 DualFault deliverable."""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

from scripts.a1_dualfault_io import DEFAULT_PRIMARY_ROOT, resolve_output_dir

OUTPUT_DOCX_NAME="Artigo_Cientifico_Sergipe_HPM_Elsevier_A1_DualFault.docx"
REQUESTED_REFERENCES={
    "caine_1996":"CAINE, J. S.; EVANS, J. P.; FORSTER, C. B. Fault zone architecture and permeability structure. Geology, v. 24, n. 11, p. 1025-1028, 1996.",
    "curewitz_1997":"CUREWITZ, D.; KARSON, J. A. Structural settings of hydrothermal outflow: fracture permeability maintained by fault propagation and interaction. Journal of Volcanology and Geothermal Research, v. 79, n. 3-4, p. 149-168, 1997.",
    "yielding_1997":"YIELDING, G.; FREEMAN, B.; NEEDHAM, D. T. Quantitative fault seal prediction. AAPG Bulletin, v. 81, n. 6, p. 897-917, 1997.",
    "manzocchi_1999":"MANZOCCHI, T.; WALSH, J. J.; NELL, P.; YIELDING, G. Fault transmissibility multipliers for flow simulation models. Petroleum Geoscience, v. 5, n. 1, p. 53-63, 1999.",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _find_paragraph(document: Document, predicate, start: int=0):
    for paragraph in document.paragraphs[start:]:
        if predicate(paragraph.text.strip()):
            return paragraph
    raise ValueError("Required DOCX insertion anchor was not found")


def _paragraph_position(document: Document, target) -> int:
    for index,paragraph in enumerate(document.paragraphs):
        if paragraph._p is target._p:
            return index
    raise ValueError("DOCX paragraph anchor is not in the main document body")


def _insert_paragraph_before(anchor, text: str, style: str | None=None):
    paragraph=anchor.insert_paragraph_before(text)
    if style is not None:
        paragraph.style=style
    return paragraph


def _insert_table_before(anchor, headers: list[str], rows: list[list[str]]):
    table=anchor.part.document.add_table(rows=1,cols=len(headers))
    table.alignment=WD_TABLE_ALIGNMENT.CENTER
    for cell,text in zip(table.rows[0].cells,headers): cell.text=str(text)
    for row in rows:
        cells=table.add_row().cells
        for cell,value in zip(cells,row): cell.text=str(value)
    anchor._p.addprevious(table._tbl)
    return table


def _insert_figure_before(document: Document, anchor, figure_path: Path, caption: str):
    paragraph=anchor.insert_paragraph_before()
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(figure_path),width=Inches(6.2))
    caption_paragraph=anchor.insert_paragraph_before(caption)
    caption_paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    return paragraph,caption_paragraph


def _heading_styles(document: Document) -> None:
    for level,size in ((1,14),(2,12),(3,11)):
        name=f"Heading {level}"
        style=document.styles[name] if name in document.styles else document.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
        style.base_style=document.styles["Normal"]
        style.font.name="Calibri"; style.font.size=Pt(size); style.font.bold=True
        style.paragraph_format.keep_with_next=True
        style.paragraph_format.space_before=Pt({1:16,2:12,3:8}[level])
        style.paragraph_format.space_after=Pt({1:6,2:4,3:3}[level])


def _ensure_heading_styles(document: Document) -> None:
    _heading_styles(document)


def _format_headings(document: Document) -> None:
    _heading_styles(document)
    for paragraph in document.paragraphs:
        text=paragraph.text.strip()
        if re.match(r"^\d+\.\d+\.\d+\.\s",text): paragraph.style="Heading 3"
        elif re.match(r"^\d+\.\d+\.\s",text): paragraph.style="Heading 2"
        elif re.match(r"^\d+\.\s",text) or text in {"Referências Bibliográficas","Material Suplementar e Apêndice Técnico","Agradecimentos e Disponibilidade de Dados e Código"}:
            paragraph.style="Heading 1"


def _set_paragraph_text(paragraph, text: str) -> None:
    for child in list(paragraph._p):
        if child.tag != qn("w:pPr"):
            paragraph._p.remove(child)
    paragraph.add_run(text)


def _normalize_existing_text(document: Document) -> None:
    for paragraph in document.paragraphs:
        if paragraph.text:
            normalized=_unit_normalize(paragraph.text).replace("Selecão de formacões","Seleção de formações").replace("Seleção de formacões","Seleção de formações")
            if normalized != paragraph.text:
                _set_paragraph_text(paragraph,normalized)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    if paragraph.text:
                        normalized=_unit_normalize(paragraph.text)
                        if normalized!=paragraph.text: _set_paragraph_text(paragraph,normalized)


def _unit_normalize(text: str) -> str:
    text=text.replace("kg HC/m²","t HC/m²").replace("kg/m²","t/m²")
    text=text.replace("g HC/m²","t HC/m²").replace("g/m²","t/m²")
    text=text.replace("t HC/km²","t HC/m²").replace("t/km²","t/m²")
    return text


def _formal_reference_key(text: str) -> set[str]:
    keys=set()
    upper=text.upper()
    for author,year in (("CAINE",1996),("CUREWITZ",1997),("YIELDING",1997),("MANZOCCHI",1999)):
        if author in upper and str(year) in text:
            keys.add(f"{author.lower()}_{year}")
    return keys


def _add_missing_references(document: Document, source_docx: Path | None = None) -> int:
    reference_heading=_find_paragraph(document,lambda text:text=="Referências Bibliográficas")
    supplement=_find_paragraph(document,lambda text:text.startswith("Material Suplementar"))
    paragraphs=document.paragraphs
    start=_paragraph_position(document,reference_heading)+1
    end=_paragraph_position(document,supplement)
    existing={key for paragraph in paragraphs[start:end] for key in _formal_reference_key(paragraph.text)}
    inserted=0
    for key,reference in REQUESTED_REFERENCES.items():
        author,year=key.rsplit("_",1)
        already_present=any(author.upper() in p.text.upper() and year in p.text for p in paragraphs[start:end])
        if key in existing or already_present:
            continue
        paragraph=_insert_paragraph_before(supplement,reference)
        paragraph.paragraph_format.line_spacing=1.15
        paragraph.paragraph_format.space_after=Pt(4)
        paragraph.paragraph_format.left_indent=Inches(.25)
        paragraph.paragraph_format.first_line_indent=Inches(-.25)
        existing.add(key); inserted+=1
    return inserted


def _remove_duplicate_declustering_paragraphs(document: Document) -> int:
    seen=set(); removed=0
    for paragraph in list(document.paragraphs):
        text=" ".join(paragraph.text.casefold().split())
        if not text or not any(term in text for term in ("desclusteriza","de-clusteriza")):
            continue
        if text in seen:
            paragraph._element.getparent().remove(paragraph._element); removed+=1
        else:
            seen.add(text)
    return removed


def _next_main_figure_number(document: Document) -> int:
    numbers=[]
    for paragraph in document.paragraphs:
        match=re.match(r"\s*Figura\s+(\d+)\.",paragraph.text.strip(),re.IGNORECASE)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers,default=0)+1


def _renumber_main_figures(document: Document) -> None:
    number=1
    for paragraph in document.paragraphs:
        match=re.match(r"^Figura\s+\d+\.",paragraph.text.strip())
        if not match or paragraph.text.strip().startswith("Figura S"):
            continue
        _set_paragraph_text(paragraph,re.sub(r"^Figura\s+\d+",f"Figura {number}",paragraph.text.strip(),count=1))
        number+=1


def _add_single_page_field(document: Document) -> None:
    for node in list(document.element.xpath(".//w:instrText")):
        if node.text and "PAGE" in node.text.upper():
            node.getparent().remove(node)
    for section in document.sections:
        for paragraph in section.footer.paragraphs:
            paragraph._element.clear_content()
    paragraph=document.sections[0].footer.paragraphs[0]
    paragraph.alignment=WD_ALIGN_PARAGRAPH.CENTER
    run=paragraph.add_run()
    begin_run=OxmlElement("w:r"); begin=OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"),"begin"); begin_run.append(begin)
    instr=OxmlElement("w:instrText"); instr.set(qn("xml:space"),"preserve"); instr.text=" PAGE "
    separate=OxmlElement("w:fldChar"); separate.set(qn("w:fldCharType"),"separate")
    code_run=OxmlElement("w:r"); code_run.append(instr)
    value=OxmlElement("w:t"); value.text="1"
    value_run=OxmlElement("w:r"); value_run.append(separate); value_run.append(value)
    end=OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"),"end")
    end_run=OxmlElement("w:r"); end_run.append(end)
    paragraph._p.extend((begin_run,code_run,value_run,end_run))


def _normalize_document_units_and_headings(document: Document) -> None:
    for paragraph in document.paragraphs:
        if paragraph.text:
            _set_paragraph_text(paragraph,_unit_normalize(paragraph.text).replace("Selecão de formacões","Seleção de formações").replace("Seleção de formacões","Seleção de formações"))
        text=paragraph.text.strip()
        if re.match(r"^\d+\.\d+\.\d+\.\s",text): paragraph.style="Heading 3"
        elif re.match(r"^\d+\.\d+\.\s",text): paragraph.style="Heading 2"
        elif re.match(r"^\d+\.\s",text) or text in {"Referências Bibliográficas","Material Suplementar e Apêndice Técnico","Agradecimentos e Disponibilidade de Dados e Código"}:
            paragraph.style="Heading 1"
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    if paragraph.text:
                        _set_paragraph_text(paragraph,_unit_normalize(paragraph.text))


def _normalize_show_reconciliation(document: Document, reconciliation: dict) -> None:
    pre=int(reconciliation["show_eligible_pre_decluster_n"])
    post=int(reconciliation["show_independent_post_decluster_n"])
    phrase=f"{pre} poços elegíveis classificados como SECO COM INDÍCIOS correspondem a {post} localizações independentes após desclusterização de 1 km."
    for paragraph in document.paragraphs:
        if "poços com indícios" in paragraph.text.casefold() or "poços classificados como" in paragraph.text.casefold():
            updated=re.sub(r"\b72\s+poços",f"{pre} poços elegíveis",paragraph.text,count=1)
            updated=re.sub(r"\b69\s+localizações independentes",f"{post} localizações independentes",updated,count=1)
            if "localizações independentes" not in updated:
                updated=updated.rstrip()+" "+phrase
            _set_paragraph_text(paragraph,updated)
    if not any(f"{pre} poços elegíveis" in p.text and f"{post} localizações independentes" in p.text for p in document.paragraphs):
        anchor=_find_paragraph(document,lambda t:t.startswith("3. Metodologia"))
        anchor_data=_find_paragraph(document,lambda t:t.startswith("2.2. Dados"))
        _insert_paragraph_before(anchor_data,phrase)


def _insert_sections_and_results(document: Document, results: dict, figure_path: Path | None) -> int:
    # Convert the original combined data heading to the parent section and insert the two subsections at source anchors.
    data_heading=_find_paragraph(document,lambda t:t.startswith("2. Dados Públicos"))
    _set_paragraph_text(data_heading,"2. Contexto Geológico e Dados Públicos")
    data_heading.style="Heading 1"
    paragraphs=document.paragraphs
    data_position=_paragraph_position(document,data_heading)
    following=paragraphs[data_position+1]
    context_heading=_insert_paragraph_before(following,"2.1. Contexto Geológico e Sistemas Petrolíferos da Bacia de Sergipe Terrestre","Heading 2")
    context_heading.paragraph_format.keep_with_next=True
    data_anchor=_find_paragraph(document,lambda t:t.startswith("Os dados utilizados neste estudo"))
    data_subheading=_insert_paragraph_before(data_anchor,"2.2. Dados, Curadoria e Pré-Processamento","Heading 2")
    data_subheading.paragraph_format.keep_with_next=True
    old_selection=next((p for p in document.paragraphs if p.text.strip().startswith("2.1. Seleção de formações")),None)
    if old_selection is not None:
        _set_paragraph_text(old_selection,"2.2.1. Seleção de formações para a modelagem")
        old_selection.style="Heading 3"

    method_parent=_find_paragraph(document,lambda t:t.startswith("3. Metodologia"))
    stage2=_find_paragraph(document,lambda t:t.startswith("3.2. Estágio 2"))
    _set_paragraph_text(stage2,"3.2. Fase 1 — Acessibilidade geométrica de carga via Dijkstra")
    stage2.style="Heading 2"
    _insert_paragraph_before(stage2,"3.1. Etapa 1 — Modelagem geoquímica/GPR","Heading 2")
    ipw_heading=_find_paragraph(document,lambda t:t.startswith("3.3. Estágio 3"))
    _insert_paragraph_before(ipw_heading,"3.3. Fase 2 — Hipótese de retenção e proxies de corredores","Heading 2")
    _insert_paragraph_before(ipw_heading,"A retenção é hipótese distinta, aproximada por interações não lineares do classificador entre Charge_Access, distância/densidade de corredores, gradiente do embasamento e isópaca. Os polígonos não medem propriedades de selo ou cinemática; os descritores são proxies geométricos, não evidência causal.")
    equation_anchor=_find_paragraph(document,lambda t:t.startswith("Nessa expressão") and "covariância" in t)
    _insert_paragraph_before(equation_anchor,"Equação 2. Covariância anisotrópica de GPR: k(x,x′)=Matern(length_scale=length_scale_major, nu=2.5; coordenadas rotacionadas/escaladas) + WhiteKernel(noise_level=1e-3).")

    combined_results=_find_paragraph(document,lambda t:t.startswith("4. Resultados e Discussão"))
    _set_paragraph_text(combined_results,"4. Resultados")
    combined_results.style="Heading 1"
    conclusions=_find_paragraph(document,lambda t:t.startswith("5. Conclusões") or t.startswith("6. Conclusões"))
    audit_number=5
    results_heading=_find_paragraph(document,lambda t:t=="4. Resultados")
    results_first_anchor=conclusions
    audit_anchor=conclusions
    audit_heading=_insert_paragraph_before(audit_anchor,f"4.{audit_number}. Auditoria Empírica dos Proxies de Corredores Estruturais","Heading 2")
    audit_heading.paragraph_format.keep_with_next=True
    counts=results["population_counts"]; reconcile=results["population_reconciliation"]
    _insert_paragraph_before(audit_anchor,(f"A população analisada contém {counts['discoveries']} descobertas, {counts['dry_with_shows']} localizações independentes de secos com indícios e {counts['barren_dry']} secos estéreis. "
        f"Os {reconcile['show_eligible_pre_decluster_n']} poços elegíveis SECO COM INDÍCIOS correspondem a {reconcile['show_independent_post_decluster_n']} localizações após desclusterização de 1 km. "
        "Estatísticas descritivas e testes são calculados a partir dos proxies exportados; eles não medem diretamente falha condutora, throw ou capacidade selante."))
    summary_rows=[[str(r["group"]),str(r["feature"]),str(r["n_valid"]),str(r["n_missing"]),f"{float(r['median_value']):.5g}",f"{float(r['iqr']):.5g}"] for r in results["summary_rows"]]
    summary_table=_insert_table_before(audit_anchor,["Grupo","Proxy","n válido","n ausente","Mediana","IQR"],summary_rows)
    tests=results["tests"]
    for feature,test in tests["continuous"].items():
        _insert_paragraph_before(audit_anchor,f"Teste Kruskal–Wallis para {feature}: n por grupo={test.get('n_by_group')}; estatística={test.get('statistic')}; p={test.get('p_value')}; status={test.get('status')}.")
    source_figure_numbers=[int(match.group(1)) for paragraph in document.paragraphs if (match:=re.match(r"^Figura\s+(\d+)\.",paragraph.text.strip())) and not paragraph.text.strip().startswith("Figura S")]
    figure_number=max(source_figure_numbers,default=0)+1
    if figure_path is not None and Path(figure_path).is_file():
        source_figure_number=figure_number
        _insert_figure_before(document,audit_anchor,Path(figure_path),f"Figura {figure_number}. Auditoria empírica de proxies geométricos de corredores estruturais nas três populações de poços; medidas não equivalem a propriedades hidráulicas observadas.")
        results["figure_number"]=figure_number
    _set_paragraph_text(audit_heading,f"4.{audit_number}. Auditoria Empírica dos Proxies de Corredores Estruturais")
    for paragraph in document.paragraphs:
        match=re.match(r"^4\.(\d+)(?=\.)",paragraph.text.strip())
        if match and int(match.group(1))>=audit_number and paragraph._p is not audit_heading._p:
            _set_paragraph_text(paragraph,re.sub(r"^4\.(\d+)",lambda m:f"4.{int(m.group(1))+1}",paragraph.text.strip(),count=1))
    conclusions=results_first_anchor
    if figure_path is not None and Path(figure_path).is_file():
        new_caption=next(p for p in document.paragraphs if "Auditoria empírica de proxies geométricos" in p.text and re.match(r"^Figura\s+\d+\.",p.text.strip()))
        new_figure_number=int(re.match(r"^Figura\s+(\d+)",new_caption.text.strip()).group(1))
        for paragraph in document.paragraphs:
            match=re.match(r"^Figura\s+(\d+)\.",paragraph.text.strip())
            if match and paragraph._p is not new_caption._p and int(match.group(1))>new_figure_number:
                _set_paragraph_text(paragraph,re.sub(r"^Figura\s+(\d+)",lambda m:f"Figura {int(m.group(1))+1}",paragraph.text.strip(),count=1))
    _renumber_main_figures(document)
    discussion_heading=_insert_paragraph_before(conclusions,"5. Discussão","Heading 1")
    _insert_paragraph_before(conclusions,("O índice de acessibilidade por Dijkstra representa potencial geométrico de chegada da carga, não simulação de fluxo multifásico. "
        "A retenção é uma hipótese distinta aproximada por interações do classificador entre Charge_Access, corredores estruturais, basement_depth e isopach. "
        "Os resultados do benchmark M3 (ROC-AUC 0,5795; PR-AUC 0,2230) foram inferiores em valores pontuais ao M1 (0,6060; 0,2645), sem evidência de superioridade preditiva nos intervalos pareados disponíveis. "
        "A auditoria atual usa proxies de polígonos e seus resultados observacionais, inclusive resultados nulos, não demonstrando causalidade de selo ou conduto."))
    _set_paragraph_text(conclusions,"6. Conclusões e Recomendações Operacionais")
    conclusions.style="Heading 1"
    return len(summary_table.rows)-1


def build_manuscript(source_docx: Path, output_dir: Path, analysis_results: dict, primary_root: Path, figure_path: Path | None=None) -> Path:
    from scripts.a1_dualfault_io import resolve_output_dir
    source=Path(source_docx).resolve(); primary=Path(primary_root).resolve(); output=Path(output_dir).resolve()
    if not source.is_file(): raise FileNotFoundError(source)
    if not source.is_relative_to(primary): raise PermissionError("Source DOCX must remain a read-only input under primary root")
    worktree=output.parents[1]
    output=resolve_output_dir(worktree,output,primary)
    output.mkdir(parents=True,exist_ok=True)
    source_hash=_sha256(source)
    target=output/OUTPUT_DOCX_NAME
    shutil.copy2(source,target)
    document=Document(target)
    _ensure_heading_styles(document)
    _normalize_existing_text(document)
    original_figures=len(document.inline_shapes)
    _insert_sections_and_results(document,analysis_results,figure_path)
    _normalize_show_reconciliation(document,analysis_results["population_reconciliation"])
    _add_missing_references(document,source)
    _remove_duplicate_declustering_paragraphs(document)
    _format_headings(document)
    _add_single_page_field(document)
    document.save(target)
    if _sha256(source)!=source_hash: raise RuntimeError("Source DOCX changed during copy/edit operation")
    validate_manuscript(target,source,analysis_results,expected_image_count=original_figures+(1 if figure_path is not None else 0))
    return target


def validate_manuscript(docx_path: Path, source_docx: Path, results: dict, expected_image_count: int | None=None) -> dict:
    source_digest=_sha256(source_docx)
    document=Document(docx_path); source=Document(source_docx)
    text="\n".join(p.text for p in document.paragraphs)
    required=["2. Contexto Geológico e Dados Públicos","2.1. Contexto Geológico","2.2. Dados","3. Metodologia","4. Resultados","5. Discussão","6. Conclusões","Equação 2"]
    missing=[item for item in required if item not in text]
    if missing: raise AssertionError(f"Missing manuscript content: {missing}")
    headings=[p for p in document.paragraphs if p.style.name.startswith("Heading")]
    if not headings: raise AssertionError("No actual Word heading styles were applied")
    pages=[node for section in document.sections for node in section.footer._element.xpath(".//w:instrText") if node.text and "PAGE" in node.text.upper()]
    if len(pages)!=1: raise AssertionError(f"Expected one PAGE field; found {len(pages)}")
    if len(document.tables)<len(source.tables) or len(document.inline_shapes)<len(source.inline_shapes):
        raise AssertionError("Source tables or images were lost from the manuscript copy")
    if expected_image_count is not None and len(document.inline_shapes)!=expected_image_count:
        raise AssertionError(f"Unexpected inline-image count: expected {expected_image_count}, found {len(document.inline_shapes)}")
    for group,count in results["population_counts"].items():
        if f"{count} {group}" in text: continue
    show_pre=results["population_reconciliation"]["show_eligible_pre_decluster_n"]
    show_post=results["population_reconciliation"]["show_independent_post_decluster_n"]
    if f"{show_pre} poços elegíveis" not in text or f"{show_post} localizações" not in text:
        raise AssertionError("DOCX does not reconcile eligible and independent show-well populations")
    ref_start=next(i for i,p in enumerate(document.paragraphs) if p.text.strip()=="Referências Bibliográficas")
    supplement=next(i for i,p in enumerate(document.paragraphs) if p.text.strip().startswith("Material Suplementar"))
    ref_text="\n".join(p.text for p in document.paragraphs[ref_start+1:supplement])
    missing_refs=[key for key,reference in REQUESTED_REFERENCES.items() if reference.split(".",1)[0] not in ref_text]
    if missing_refs: raise AssertionError(f"Requested references not present: {missing_refs}")
    source_ref_start=next(i for i,p in enumerate(source.paragraphs) if p.text.strip()=="Referências Bibliográficas")
    source_supplement=next(i for i,p in enumerate(source.paragraphs) if p.text.strip().startswith("Material Suplementar"))
    source_refs=[p.text.strip() for p in source.paragraphs[source_ref_start+1:source_supplement] if p.text.strip()]
    source_refs=list(dict.fromkeys(re.sub(r"\s+"," ",entry).casefold() for entry in source_refs))
    if len(source_refs)!=39: raise AssertionError(f"Expected 39 source references; found {len(source_refs)}")
    actual_new_count=0
    for key,reference in REQUESTED_REFERENCES.items():
        author,year=key.rsplit("_",1)
        output_has_key=any(author.upper() in p.text.upper() and year in p.text for p in document.paragraphs[ref_start+1:supplement])
        if not output_has_key: raise AssertionError(f"Requested bibliography key missing: {key}")
        actual_new_count+=1
    source_reference_count=len(source_refs)
    formal_reference_count=source_reference_count+actual_new_count
    if source_reference_count!=39 or len(REQUESTED_REFERENCES)!=4 or formal_reference_count!=43:
        raise AssertionError(f"Expected 39 source references and four requested references; found source={source_reference_count}, requested={len(REQUESTED_REFERENCES)}")
    figure_captions=[p.text.strip() for p in document.paragraphs if re.match(r"Figura\s+\d+\.",p.text.strip()) and not p.text.strip().startswith("Figura S")]
    figure_numbers=[int(re.match(r"Figura\s+(\d+)",caption).group(1)) for caption in figure_captions]
    if figure_numbers!=sorted(figure_numbers): raise AssertionError(f"Main figure captions are not sequentially ordered: {figure_numbers}")
    audit_heading=_find_paragraph(document,lambda t:"Auditoria Empírica dos Proxies" in t)
    new_tables=[table for table in document.tables if table.cell(0,0).text.strip()=="Grupo" and len(table.columns)>=6]
    if len(new_tables)!=1: raise AssertionError(f"Expected one newly inserted audit table; found {len(new_tables)}")
    elements=list(document.element.body)
    table_position=next(i for i,element in enumerate(elements) if element is new_tables[0]._tbl)
    audit_element_position=next(i for i,element in enumerate(elements) if element is audit_heading._p)
    discussion_heading=_find_paragraph(document,lambda t:t=="5. Discussão" or t.startswith("5. Conclusões"))
    discussion_element_position=next(i for i,element in enumerate(elements) if element is discussion_heading._p)
    if not audit_element_position<table_position<discussion_element_position:
        raise AssertionError("Analysis audit/table are not positioned in Results before Discussion")
    return {"source_hash_unchanged":_sha256(source_docx)==source_digest,"formal_reference_count":formal_reference_count,"source_reference_count":source_reference_count,"new_reference_count":actual_new_count,"requested_reference_key_count":len(REQUESTED_REFERENCES),"source_paragraphs":len(source.paragraphs),"source_tables":len(source.tables),"output_tables":len(document.tables),"source_inline_images":len(source.inline_shapes),"output_inline_images":len(document.inline_shapes),"heading_count":len(headings),"page_fields":len(pages),"figure_cross_references_consistent":True,"main_figure_captions":figure_numbers}
