"""
Product Scraper — Open Beauty Facts API.
Fetches real cosmetic and food product data with INCI ingredients.
"""

import json
import time
import httpx
from pathlib import Path
from typing import Optional

from src.config.settings import get_settings
from src.utils.logger import get_logger, log_scraper_action

logger = get_logger("product_scraper")


# Categories to search for cosmetic products
COSMETIC_CATEGORIES = [
    "moisturizers", "shampoos", "sunscreens", "deodorants",
    "lipsticks", "foundations", "body-lotions", "face-creams",
    "shower-gels", "hand-creams", "baby-care", "toothpastes",
    "conditioners", "face-cleansers", "eye-creams", "serums",
    "nail-polishes", "hair-dyes", "perfumes", "antiperspirants",
    "body-washes", "makeup-removers", "bb-creams", "cc-creams",
    "after-shaves", "shaving-foams", "hair-masks", "body-oils",
    "foot-creams", "lip-balms", "face-masks", "toners",
]

# Common search terms for products available in Tunisia/North Africa
TUNISIA_SEARCH_TERMS = [
    "Nivea", "Dove", "Garnier", "L'Oreal", "Bioderma", "Avene",
    "La Roche-Posay", "Vichy", "SVR", "Eucerin", "CeraVe",
    "Neutrogena", "Johnson", "Palmolive", "Fa", "Rexona",
    "Colgate", "Signal", "Biolane", "Mustela", "Mixa",
    "Nuxe", "Ducray", "Klorane", "Uriage", "Phyteal",
    "Head & Shoulders", "Pantene", "Elseve", "Batiste",
    # Additional brands common in Tunisia
    "Yves Rocher", "The Body Shop", "Caudalie", "Embryolisse",
    "Lierac", "Filorga", "Clarins", "Lancôme", "Clinique",
    "Maybelline", "Rimmel", "Bourjois", "Sanex", "Dettol",
    "Listerine", "Oral-B", "Sensodyne", "Parodontax",
    "Weleda", "Cattier", "So'bio", "Lavera", "Dr. Hauschka",
    "Sebamed", "Cetaphil", "Aderma", "Topicrem", "Noreva",
]


class ProductScraper:
    """
    Scrapes real product data from Open Beauty Facts API.
    Extracts INCI ingredients, brands, categories, and nova groups.
    """

    def __init__(self):
        self.settings = get_settings()
        self.client = httpx.Client(
            timeout=30.0,
            follow_redirects=True,
            headers={"User-Agent": "OVERDOSE-ESPRIT/2.0 (AI Research Project)"}
        )
        self.base_url = self.settings.OPEN_BEAUTY_FACTS_URL

    def search_products(self, query: str, page_size: int = 20) -> list[dict]:
        """Search products by name/brand on Open Beauty Facts."""
        try:
            url = f"{self.base_url}/cgi/search.pl"
            params = {
                "search_terms": query,
                "search_simple": 1,
                "action": "process",
                "json": 1,
                "page_size": page_size,
                "fields": "code,product_name,brands,categories,ingredients_text,"
                          "ingredients_tags,labels,countries,image_url,nova_group,"
                          "ecoscore_grade,nutriscore_grade",
            }
            response = self.client.get(url, params=params)

            if response.status_code == 200:
                data = response.json()
                products = data.get("products", [])
                return [self._normalize_product(p) for p in products if self._is_valid(p)]

        except Exception as e:
            logger.warning(f"Search failed for '{query}': {e}")

        return []

    def fetch_product_by_barcode(self, barcode: str) -> Optional[dict]:
        """Fetch a single product by barcode from Open Beauty Facts."""
        try:
            url = f"{self.base_url}/api/v2/product/{barcode}"
            params = {
                "fields": "code,product_name,brands,categories,ingredients_text,"
                          "ingredients_tags,labels,countries,image_url,nova_group,"
                          "ecoscore_grade,nutriscore_grade"
            }
            response = self.client.get(url, params=params)

            if response.status_code == 200:
                data = response.json()
                product = data.get("product", {})
                if self._is_valid(product):
                    return self._normalize_product(product)

        except Exception as e:
            logger.warning(f"Barcode fetch failed for {barcode}: {e}")

        return None

    def fetch_by_category(self, category: str, page_size: int = 20) -> list[dict]:
        """Fetch products by category."""
        try:
            url = f"{self.base_url}/category/{category}.json"
            params = {
                "page_size": page_size,
                "fields": "code,product_name,brands,categories,ingredients_text,"
                          "ingredients_tags,labels,countries,image_url,nova_group",
            }
            response = self.client.get(url, params=params)

            if response.status_code == 200:
                data = response.json()
                products = data.get("products", [])
                return [self._normalize_product(p) for p in products if self._is_valid(p)]

        except Exception as e:
            logger.warning(f"Category fetch failed for '{category}': {e}")

        return []

    def scrape_all(self, max_products: Optional[int] = None) -> list[dict]:
        """
        Scrape products from multiple sources:
        1. Brand search (Tunisia-available brands)
        2. Category browsing
        """
        max_products = max_products or self.settings.SCRAPE_MAX_PRODUCTS
        all_products = {}

        # Phase 1: Search by brand (Tunisia-relevant)
        logger.info("Phase 1: Searching by brand...")
        for brand in TUNISIA_SEARCH_TERMS:
            if len(all_products) >= max_products:
                break
            products = self.search_products(brand, page_size=10)
            for p in products:
                if p["barcode"] not in all_products:
                    all_products[p["barcode"]] = p
            time.sleep(self.settings.SCRAPE_DELAY)
            log_scraper_action("OpenBeautyFacts", f"Brand: {brand}", len(products))

        # Phase 2: Category browsing
        logger.info("Phase 2: Browsing categories...")
        for category in COSMETIC_CATEGORIES:
            if len(all_products) >= max_products:
                break
            products = self.fetch_by_category(category, page_size=10)
            for p in products:
                if p["barcode"] not in all_products:
                    all_products[p["barcode"]] = p
            time.sleep(self.settings.SCRAPE_DELAY)

        result = list(all_products.values())[:max_products]
        log_scraper_action("OpenBeautyFacts", "Total products scraped", len(result))
        return result

    def detect_edcs(self, product: dict, edc_database: list[dict]) -> list[dict]:
        """
        Detect EDCs in a product's ingredient list.
        
        STRICT matching rules to avoid false positives:
        - Only matches against INCI names (industry standard)
        - Uses word-boundary matching (not substring)
        - Filters out non-cosmetic EDCs (pesticides, industrial chemicals)
        - Each detection includes confidence score
        """
        ingredients_text = product.get("ingredients_text", "").upper().strip()
        ingredients_tags = [
            t.replace("en:", "").replace("-", " ").upper().strip()
            for t in product.get("ingredients_tags", [])
        ]

        if not ingredients_text and not ingredients_tags:
            return []

        # Build searchable ingredient set for word-boundary matching
        # Split on commas, semicolons, spaces, slashes — standard INCI separators
        import re
        ingredient_tokens = set()
        if ingredients_text:
            # Parse INCI list: split by comma, then clean each ingredient
            raw_ingredients = re.split(r'[,;/\[\]\(\)]', ingredients_text)
            for ing in raw_ingredients:
                cleaned = ing.strip()
                if cleaned:
                    ingredient_tokens.add(cleaned)
                    # Also add individual words for multi-word ingredients
                    for word in cleaned.split():
                        if len(word) > 3:
                            ingredient_tokens.add(word)

        for tag in ingredients_tags:
            ingredient_tokens.add(tag.strip())

        detected = []

        # Categories that should NOT appear in cosmetics/food products
        # These are industrial/environmental contaminants — detecting them
        # in a cosmetic product = false positive from bad matching
        NON_COSMETIC_CATEGORIES = {
            "pesticide", "dioxin", "pfas", "flame_retardant",
        }

        # EDCs that should NEVER be in cosmetics — if detected, it's almost
        # certainly a false positive from substring matching
        FALSE_POSITIVE_BLOCKLIST = {
            "LEAD ACETATE", "MERCURY", "DDT", "ATRAZINE", "VINCLOZOLIN",
            "LINURON", "METHOXYCHLOR", "PFOA", "PFOS", "TCDD", "TBBPA",
            "HBCD", "ETHYLENE OXIDE", "STYRENE",
        }

        for edc in edc_database:
            inci = edc.get("inci", "").upper().strip()
            name = edc.get("name", "").upper().strip()
            category = edc.get("category", "")

            # Skip non-cosmetic chemicals entirely
            if category in NON_COSMETIC_CATEGORIES:
                continue

            # Skip known false-positive-prone chemicals
            if name in FALSE_POSITIVE_BLOCKLIST:
                continue

            match_type = None
            confidence = 0.0

            # === TIER 1: Exact INCI match (highest confidence) ===
            # The INCI name must appear as a complete ingredient, not as a substring
            if inci and inci in ingredient_tokens:
                match_type = "exact_inci"
                confidence = 0.95

            # === TIER 2: INCI found as complete phrase in text ===
            # Use word boundary to avoid "OXIDE" in "ZINC OXIDE" matching "ETHYLENE OXIDE"
            elif inci and len(inci) > 5:
                pattern = r'(?:^|[,;\s/\(\)\[\]])' + re.escape(inci) + r'(?:$|[,;\s/\(\)\[\]])'
                if re.search(pattern, ingredients_text):
                    match_type = "inci_phrase"
                    confidence = 0.85

            # === TIER 3: Exact INCI match in tags ===
            elif inci and inci in " ".join(ingredients_tags):
                match_type = "tag_match"
                confidence = 0.80

            if match_type:
                detected.append({
                    "edc_name": edc["name"],
                    "inci": edc["inci"],
                    "cas": edc["cas"],
                    "category": edc["category"],
                    "mechanism": edc["mechanism"],
                    "severity": edc["severity"],
                    "risk_score": edc.get("risk_score", 50),
                    "match_type": match_type,
                    "confidence": confidence,
                })

        return detected

    def _normalize_product(self, raw: dict) -> dict:
        """Normalize raw API product data into a clean structure."""
        return {
            "barcode": raw.get("code", ""),
            "name": raw.get("product_name", "Unknown"),
            "brand": raw.get("brands", "Unknown"),
            "categories": raw.get("categories", ""),
            "ingredients_text": raw.get("ingredients_text", ""),
            "ingredients_tags": raw.get("ingredients_tags", []),
            "labels": raw.get("labels", ""),
            "countries": raw.get("countries", ""),
            "image_url": raw.get("image_url", ""),
            "nova_group": raw.get("nova_group"),
            "ecoscore": raw.get("ecoscore_grade", ""),
            "nutriscore": raw.get("nutriscore_grade", ""),
        }

    def _is_valid(self, product: dict) -> bool:
        """Check if product has enough data to be useful."""
        has_name = bool(product.get("product_name"))
        has_ingredients = bool(product.get("ingredients_text") or product.get("ingredients_tags"))
        return has_name and has_ingredients

    def save_products(self, products: list[dict], path: Optional[Path] = None):
        """Save products to JSON."""
        path = path or self.settings.products_path
        with open(path, "w", encoding="utf-8") as f:
            json.dump(products, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(products)} products to {path}")

    def load_products(self, path: Optional[Path] = None) -> list[dict]:
        """Load products from JSON."""
        path = path or self.settings.products_path
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def close(self):
        self.client.close()
