"""
EDC (Endocrine Disrupting Chemicals) Scraper.
Sources: PubChem REST API + curated ECHA/EPA/TEDX databases.
Fetches real toxicology data for known endocrine disruptors.
"""

import json
import time
import httpx
from pathlib import Path
from typing import Optional

from src.config.settings import get_settings
from src.utils.logger import get_logger, log_scraper_action

logger = get_logger("edc_scraper")


# Curated list of known EDCs with CAS numbers from ECHA/EPA/TEDX
# These are REAL endocrine disruptors identified by regulatory agencies
KNOWN_EDCS = [
    # === Parabens ===
    {"name": "Methylparaben", "cas": "99-76-3", "inci": "METHYLPARABEN", "category": "paraben",
     "mechanism": "Estrogen receptor agonist", "severity": "moderate"},
    {"name": "Ethylparaben", "cas": "120-47-8", "inci": "ETHYLPARABEN", "category": "paraben",
     "mechanism": "Estrogen receptor agonist", "severity": "moderate"},
    {"name": "Propylparaben", "cas": "94-13-3", "inci": "PROPYLPARABEN", "category": "paraben",
     "mechanism": "Estrogen receptor agonist", "severity": "high"},
    {"name": "Butylparaben", "cas": "94-26-8", "inci": "BUTYLPARABEN", "category": "paraben",
     "mechanism": "Estrogen receptor agonist", "severity": "high"},
    {"name": "Isobutylparaben", "cas": "4247-02-3", "inci": "ISOBUTYLPARABEN", "category": "paraben",
     "mechanism": "Estrogen receptor agonist", "severity": "high"},

    # === Phthalates ===
    {"name": "Diethylphthalate", "cas": "84-66-2", "inci": "DIETHYL PHTHALATE", "category": "phthalate",
     "mechanism": "Anti-androgen", "severity": "moderate"},
    {"name": "Dibutylphthalate", "cas": "84-74-2", "inci": "DIBUTYL PHTHALATE", "category": "phthalate",
     "mechanism": "Anti-androgen + reproductive toxicant", "severity": "critical"},
    {"name": "DEHP", "cas": "117-81-7", "inci": "BIS(2-ETHYLHEXYL) PHTHALATE", "category": "phthalate",
     "mechanism": "Anti-androgen + reproductive toxicant", "severity": "critical"},
    {"name": "Dimethylphthalate", "cas": "131-11-3", "inci": "DIMETHYL PHTHALATE", "category": "phthalate",
     "mechanism": "Anti-androgen", "severity": "low"},
    {"name": "Benzylbutylphthalate", "cas": "85-68-7", "inci": "BUTYL BENZYL PHTHALATE", "category": "phthalate",
     "mechanism": "Anti-androgen + estrogen agonist", "severity": "high"},

    # === Bisphenols ===
    {"name": "Bisphenol A", "cas": "80-05-7", "inci": "BISPHENOL A", "category": "bisphenol",
     "mechanism": "Estrogen receptor agonist + thyroid disruption", "severity": "critical"},
    {"name": "Bisphenol S", "cas": "80-09-1", "inci": "BISPHENOL S", "category": "bisphenol",
     "mechanism": "Estrogen receptor agonist", "severity": "high"},
    {"name": "Bisphenol F", "cas": "620-92-8", "inci": "BISPHENOL F", "category": "bisphenol",
     "mechanism": "Estrogen receptor agonist", "severity": "high"},

    # === UV Filters ===
    {"name": "Benzophenone-3", "cas": "131-57-7", "inci": "BENZOPHENONE-3", "category": "uv_filter",
     "mechanism": "Estrogen agonist + anti-androgen", "severity": "high"},
    {"name": "Octinoxate", "cas": "5466-77-3", "inci": "ETHYLHEXYL METHOXYCINNAMATE", "category": "uv_filter",
     "mechanism": "Estrogen agonist + thyroid disruption", "severity": "high"},
    {"name": "Homosalate", "cas": "118-56-9", "inci": "HOMOSALATE", "category": "uv_filter",
     "mechanism": "Estrogen/androgen disruption", "severity": "moderate"},
    {"name": "Octocrylene", "cas": "6197-30-4", "inci": "OCTOCRYLENE", "category": "uv_filter",
     "mechanism": "Estrogen agonist", "severity": "moderate"},
    {"name": "4-MBC", "cas": "36861-47-9", "inci": "4-METHYLBENZYLIDENE CAMPHOR", "category": "uv_filter",
     "mechanism": "Estrogen agonist + thyroid disruption", "severity": "high"},

    # === Phenols ===
    {"name": "Triclosan", "cas": "3380-34-5", "inci": "TRICLOSAN", "category": "phenol",
     "mechanism": "Thyroid disruption + estrogen agonist", "severity": "critical"},
    {"name": "Resorcinol", "cas": "108-46-3", "inci": "RESORCINOL", "category": "phenol",
     "mechanism": "Thyroid disruption", "severity": "moderate"},
    {"name": "4-Nonylphenol", "cas": "104-40-5", "inci": "NONYLPHENOL", "category": "phenol",
     "mechanism": "Estrogen agonist", "severity": "critical"},

    # === Musks ===
    {"name": "Galaxolide", "cas": "1222-05-5", "inci": "HEXAMETHYLINDANOPYRAN", "category": "musk",
     "mechanism": "Estrogen agonist + bioaccumulation", "severity": "moderate"},
    {"name": "Tonalide", "cas": "21145-77-7", "inci": "ACETYL HEXAMETHYL TETRALIN", "category": "musk",
     "mechanism": "Estrogen agonist", "severity": "moderate"},
    {"name": "Musk Ketone", "cas": "81-14-1", "inci": "MUSK KETONE", "category": "musk",
     "mechanism": "Estrogen agonist", "severity": "moderate"},
    {"name": "Musk Xylene", "cas": "81-15-2", "inci": "MUSK XYLENE", "category": "musk",
     "mechanism": "Estrogen agonist + possible carcinogen", "severity": "high"},

    # === Siloxanes ===
    {"name": "Cyclotetrasiloxane (D4)", "cas": "556-67-2", "inci": "CYCLOTETRASILOXANE", "category": "siloxane",
     "mechanism": "Estrogen agonist + reproductive toxicant", "severity": "high"},
    {"name": "Cyclopentasiloxane (D5)", "cas": "541-02-6", "inci": "CYCLOPENTASILOXANE", "category": "siloxane",
     "mechanism": "Weak estrogen agonist", "severity": "moderate"},
    {"name": "Cyclohexasiloxane (D6)", "cas": "540-97-6", "inci": "CYCLOMETHICONE", "category": "siloxane",
     "mechanism": "Bioaccumulation potential", "severity": "low"},

    # === Heavy Metals ===
    {"name": "Lead Acetate", "cas": "301-04-2", "inci": "LEAD ACETATE", "category": "heavy_metal",
     "mechanism": "Neurotoxicant + reproductive toxicant", "severity": "critical"},
    {"name": "Mercury", "cas": "7439-97-6", "inci": "MERCURY", "category": "heavy_metal",
     "mechanism": "Neurotoxicant + thyroid disruption", "severity": "critical"},

    # === Formaldehyde Releasers ===
    {"name": "DMDM Hydantoin", "cas": "6440-58-0", "inci": "DMDM HYDANTOIN", "category": "formaldehyde_releaser",
     "mechanism": "Formaldehyde release + sensitizer", "severity": "high"},
    {"name": "Imidazolidinyl Urea", "cas": "39236-46-9", "inci": "IMIDAZOLIDINYL UREA", "category": "formaldehyde_releaser",
     "mechanism": "Formaldehyde release", "severity": "moderate"},
    {"name": "Diazolidinyl Urea", "cas": "78491-02-8", "inci": "DIAZOLIDINYL UREA", "category": "formaldehyde_releaser",
     "mechanism": "Formaldehyde release", "severity": "moderate"},
    {"name": "Quaternium-15", "cas": "51229-78-8", "inci": "QUATERNIUM-15", "category": "formaldehyde_releaser",
     "mechanism": "Formaldehyde release + strong sensitizer", "severity": "high"},
    {"name": "Bronopol", "cas": "52-51-7", "inci": "2-BROMO-2-NITROPROPANE-1,3-DIOL", "category": "formaldehyde_releaser",
     "mechanism": "Formaldehyde release + nitrosamine precursor", "severity": "high"},

    # === Fragrances & Others ===
    {"name": "Butylated Hydroxyanisole (BHA)", "cas": "25013-16-5", "inci": "BHA", "category": "antioxidant",
     "mechanism": "Estrogen agonist + possible carcinogen", "severity": "high"},
    {"name": "Butylated Hydroxytoluene (BHT)", "cas": "128-37-0", "inci": "BHT", "category": "antioxidant",
     "mechanism": "Weak estrogen agonist", "severity": "low"},
    {"name": "Styrene", "cas": "100-42-5", "inci": "STYRENE", "category": "solvent",
     "mechanism": "Possible carcinogen + neurotoxicant", "severity": "high"},
    {"name": "Toluene", "cas": "108-88-3", "inci": "TOLUENE", "category": "solvent",
     "mechanism": "Reproductive toxicant + neurotoxicant", "severity": "high"},
    {"name": "Ethylene Oxide", "cas": "75-21-8", "inci": "ETHYLENE OXIDE", "category": "sterilizer",
     "mechanism": "Carcinogen + reproductive toxicant", "severity": "critical"},

    # === Additional EDCs from TEDX list ===
    {"name": "Atrazine", "cas": "1912-24-9", "inci": "ATRAZINE", "category": "pesticide",
     "mechanism": "Aromatase induction + HPG axis disruption", "severity": "critical"},
    {"name": "Vinclozolin", "cas": "50471-44-8", "inci": "VINCLOZOLIN", "category": "pesticide",
     "mechanism": "Anti-androgen", "severity": "high"},
    {"name": "Linuron", "cas": "330-55-2", "inci": "LINURON", "category": "pesticide",
     "mechanism": "Anti-androgen", "severity": "high"},
    {"name": "Methoxychlor", "cas": "72-43-5", "inci": "METHOXYCHLOR", "category": "pesticide",
     "mechanism": "Estrogen agonist + anti-androgen", "severity": "critical"},
    {"name": "DDT", "cas": "50-29-3", "inci": "DDT", "category": "pesticide",
     "mechanism": "Estrogen agonist + anti-androgen", "severity": "critical"},

    # === Perfluorinated Compounds ===
    {"name": "PFOA", "cas": "335-67-1", "inci": "PERFLUOROOCTANOIC ACID", "category": "pfas",
     "mechanism": "Thyroid disruption + immunotoxicant", "severity": "critical"},
    {"name": "PFOS", "cas": "1763-23-1", "inci": "PERFLUOROOCTANE SULFONATE", "category": "pfas",
     "mechanism": "Thyroid disruption + reproductive toxicant", "severity": "critical"},

    # === Dioxins & PCBs ===
    {"name": "TCDD", "cas": "1746-01-6", "inci": "2,3,7,8-TETRACHLORODIBENZO-P-DIOXIN", "category": "dioxin",
     "mechanism": "AhR agonist + multi-system EDC", "severity": "critical"},

    # === Flame Retardants ===
    {"name": "TBBPA", "cas": "79-94-7", "inci": "TETRABROMOBISPHENOL A", "category": "flame_retardant",
     "mechanism": "Thyroid disruption", "severity": "high"},
    {"name": "HBCD", "cas": "3194-55-6", "inci": "HEXABROMOCYCLODODECANE", "category": "flame_retardant",
     "mechanism": "Thyroid disruption + neurotoxicant", "severity": "critical"},

    # === Cosmetic-specific EDCs ===
    {"name": "Oxybenzone", "cas": "131-57-7", "inci": "OXYBENZONE", "category": "uv_filter",
     "mechanism": "Estrogen agonist + anti-androgen + thyroid", "severity": "high"},
    {"name": "Octisalate", "cas": "118-60-5", "inci": "ETHYLHEXYL SALICYLATE", "category": "uv_filter",
     "mechanism": "Weak estrogen agonist", "severity": "low"},
    {"name": "Avobenzone", "cas": "70356-09-1", "inci": "BUTYL METHOXYDIBENZOYLMETHANE", "category": "uv_filter",
     "mechanism": "Possible hormone disruption under UV", "severity": "low"},
    {"name": "Benzophenone-1", "cas": "131-56-6", "inci": "BENZOPHENONE-1", "category": "uv_filter",
     "mechanism": "Estrogen agonist", "severity": "high"},
    {"name": "Benzophenone-2", "cas": "131-55-5", "inci": "BENZOPHENONE-2", "category": "uv_filter",
     "mechanism": "Estrogen agonist + anti-thyroid", "severity": "high"},
]


class EDCScraper:
    """
    Scrapes real EDC data from PubChem REST API.
    Enriches curated ECHA/EPA/TEDX database with molecular properties.
    """

    def __init__(self):
        self.settings = get_settings()
        self.client = httpx.Client(timeout=30.0, follow_redirects=True)
        self.pubchem_url = self.settings.PUBCHEM_API_URL

    def fetch_pubchem_data(self, cas: str, name: str) -> Optional[dict]:
        """
        Fetch molecular data from PubChem REST API with retry + backoff.
        Returns: molecular weight, SMILES, InChIKey, synonyms, etc.
        """
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # Search by CAS number
                url = f"{self.pubchem_url}/compound/name/{cas}/property/MolecularWeight,MolecularFormula,CanonicalSMILES,InChIKey,IUPACName,XLogP/JSON"
                response = self.client.get(url)

                if response.status_code == 200:
                    data = response.json()
                    props = data.get("PropertyTable", {}).get("Properties", [{}])[0]
                    return self._parse_pubchem_props(props)

                # Fallback: search by name
                url = f"{self.pubchem_url}/compound/name/{name}/property/MolecularWeight,MolecularFormula,CanonicalSMILES,InChIKey,IUPACName,XLogP/JSON"
                response = self.client.get(url)

                if response.status_code == 200:
                    data = response.json()
                    props = data.get("PropertyTable", {}).get("Properties", [{}])[0]
                    return self._parse_pubchem_props(props)

                # 404 = compound not found, no point retrying
                if response.status_code == 404:
                    return None

            except Exception as e:
                if attempt < max_retries - 1:
                    wait = (attempt + 1) * 2
                    logger.warning(f"PubChem attempt {attempt+1} failed for {name}: {e}. Retrying in {wait}s...")
                    import time
                    time.sleep(wait)
                else:
                    logger.warning(f"PubChem fetch failed for {name} ({cas}) after {max_retries} attempts: {e}")

        return None

    def _parse_pubchem_props(self, props: dict) -> dict:
        """Parse PubChem property response into clean dict."""
        return {
            "cid": props.get("CID"),
            "molecular_weight": props.get("MolecularWeight"),
            "molecular_formula": props.get("MolecularFormula"),
            "smiles": props.get("CanonicalSMILES"),
            "inchikey": props.get("InChIKey"),
            "iupac_name": props.get("IUPACName"),
            "xlogp": props.get("XLogP"),
        }
    def fetch_toxicity_data(self, cid: int) -> Optional[dict]:
        """Fetch toxicity assay data from PubChem BioAssay."""
        try:
            url = f"{self.pubchem_url}/compound/cid/{cid}/assaysummary/JSON"
            response = self.client.get(url)
            if response.status_code == 200:
                data = response.json()
                assays = data.get("AssaySummaries", {}).get("AssaySummary", [])

                # Count active vs inactive in endocrine-related assays
                endocrine_keywords = ["estrogen", "androgen", "thyroid", "aromatase",
                                      "steroid", "hormone", "receptor", "ER ", "AR "]
                active_count = 0
                total_endocrine = 0

                for assay in assays[:100]:  # Limit to first 100 assays
                    assay_name = assay.get("AssayName", "").lower()
                    if any(kw.lower() in assay_name for kw in endocrine_keywords):
                        total_endocrine += 1
                        if assay.get("ActiveOutcome", 0) > 0:
                            active_count += 1

                return {
                    "total_bioassays": len(assays),
                    "endocrine_assays": total_endocrine,
                    "active_endocrine": active_count,
                    "activity_ratio": active_count / max(total_endocrine, 1),
                }
        except Exception as e:
            logger.warning(f"Toxicity fetch failed for CID {cid}: {e}")

        return None

    def build_database(self, max_items: Optional[int] = None) -> list[dict]:
        """
        Build comprehensive EDC database by enriching curated list
        with real PubChem molecular data.
        """
        max_items = max_items or self.settings.SCRAPE_MAX_EDC
        edcs = KNOWN_EDCS[:max_items]
        enriched = []

        for i, edc in enumerate(edcs):
            logger.info(f"[{i+1}/{len(edcs)}] Enriching {edc['name']}...")

            entry = {**edc}

            # Fetch PubChem molecular properties
            pubchem_data = self.fetch_pubchem_data(edc["cas"], edc["name"])
            if pubchem_data:
                entry["pubchem"] = pubchem_data

                # Fetch toxicity data if we have a CID
                if pubchem_data.get("cid"):
                    tox_data = self.fetch_toxicity_data(pubchem_data["cid"])
                    if tox_data:
                        entry["toxicity"] = tox_data

            # Calculate risk score (0-100)
            entry["risk_score"] = self._calculate_risk_score(entry)

            enriched.append(entry)

            # Respect rate limits
            time.sleep(self.settings.SCRAPE_DELAY)

        log_scraper_action("PubChem + ECHA/EPA", "EDC database built", len(enriched))
        return enriched

    def _calculate_risk_score(self, edc: dict) -> float:
        """Calculate a 0-100 risk score based on available data."""
        score = 0.0

        # Severity base score
        severity_map = {"critical": 40, "high": 30, "moderate": 20, "low": 10}
        score += severity_map.get(edc.get("severity", "low"), 10)

        # Lipophilicity (XLogP > 3 = bioaccumulative)
        xlogp = edc.get("pubchem", {}).get("xlogp")
        if xlogp and xlogp > 3:
            score += min(20, (xlogp - 3) * 5)

        # Bioassay activity ratio
        activity = edc.get("toxicity", {}).get("activity_ratio", 0)
        score += activity * 30

        # Multi-mechanism penalty
        mechanisms = edc.get("mechanism", "").lower()
        mechanism_count = sum(1 for m in ["estrogen", "androgen", "thyroid", "aromatase",
                                           "reproductive", "carcinogen", "neurotox"]
                             if m in mechanisms)
        score += min(10, mechanism_count * 3)

        return min(100.0, round(score, 1))

    def save_database(self, edcs: list[dict], path: Optional[Path] = None):
        """Save EDC database to JSON."""
        path = path or self.settings.edc_database_path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(edcs, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(edcs)} EDCs to {path}")

    def load_database(self, path: Optional[Path] = None) -> list[dict]:
        """Load EDC database from JSON."""
        path = path or self.settings.edc_database_path
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def close(self):
        self.client.close()
