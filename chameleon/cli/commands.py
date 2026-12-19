"""
CLI commands for the Chameleon framework.

Provides the main CLI interface for:
- Creating and managing projects
- Running evaluations
- Analyzing results
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, List, Tuple

from chameleon.core.schemas import Modality, BackendType
from chameleon.core.project import Project, list_projects
from chameleon.core.config import ChameleonConfig
from chameleon.cli.validators import (
    get_validated_input,
    get_validated_input_with_default,
    validate_project_name,
    validate_miu_values,
    validate_model_name,
    validate_vendor,
    validate_api_key,
    validate_integer,
    get_yes_no,
    get_choice,
    get_choice_with_skip,
    confirm_input,
    ValidationError,
)
from chameleon.cli.browser_helpers import (
    get_vendor_models_url,
    get_fallback_models_for_vendor,
    parse_models_for_vendor,
    BROWSER_LOOKUP_INSTRUCTIONS,
)
from chameleon.cli.model_lookup import get_search_url, get_huggingface_search_url
from chameleon.cli.data_upload import run_file_upload_flow, validate_uploaded_data
from chameleon.cli.onboarding import (
    DEFAULT_PROJECTS_DIR,
    cmd_demo,
    cmd_doctor,
    cmd_init_noninteractive,
    cmd_ui,
    cmd_validate,
    direct_target_settings,
    distortion_preset,
    generator_target_settings,
    project_api_key,
    project_command,
    write_user_config,
)

# Flag to enable browser lookups (can be disabled for testing)
ENABLE_BROWSER_LOOKUPS = True

# OTHER is a storage value for plugins, without a built-in CLI module.
CLI_MODALITIES = tuple(m.value for m in Modality if m != Modality.OTHER)


def fetch_models_with_browser(vendor: str) -> Tuple[List[str], bool]:
    """
    Fetch latest models from vendor documentation using browser.
    
    This function uses browser MCP tools if available.
    Falls back to hardcoded lists if browser is not available.
    
    Args:
        vendor: Vendor name (openai, anthropic, etc.)
    
    Returns:
        Tuple of (model_list, fetched_from_browser)
    """
    if not ENABLE_BROWSER_LOOKUPS:
        return get_fallback_models_for_vendor(vendor), False
    
    url = get_vendor_models_url(vendor)
    if not url:
        return get_fallback_models_for_vendor(vendor), False
    
    print(BROWSER_LOOKUP_INSTRUCTIONS.format(vendor=vendor.title(), url=url))
    
    # The actual browser call happens through MCP - we return the URL
    # and signal that browser lookup should be attempted
    return get_fallback_models_for_vendor(vendor), False


def search_model_info(query: str) -> str:
    """
    Get search URL for unknown model.
    
    Returns URL that can be used with browser tools.
    """
    return get_search_url(query)


def print_banner():
    """Print the Chameleon banner."""
    if not sys.stdout.isatty():
        return
    # Enable ANSI colors on Windows
    if sys.platform == 'win32':
        os.system('')  # Enable ANSI escape sequences on Windows
    
    GREEN = '\033[92m'
    CYAN = '\033[96m'
    RESET = '\033[0m'
    
    banner = f"""
{GREEN}     ██████╗██╗  ██╗ █████╗ ███╗   ███╗███████╗██╗     ███████╗ ██████╗ ███╗   ██╗
    ██╔════╝██║  ██║██╔══██╗████╗ ████║██╔════╝██║     ██╔════╝██╔═══██╗████╗  ██║
    ██║     ███████║███████║██╔████╔██║█████╗  ██║     █████╗  ██║   ██║██╔██╗ ██║
    ██║     ██╔══██║██╔══██║██║╚██╔╝██║██╔══╝  ██║     ██╔══╝  ██║   ██║██║╚██╗██║
    ╚██████╗██║  ██║██║  ██║██║ ╚═╝ ██║███████╗███████╗███████╗╚██████╔╝██║ ╚████║
     ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝╚══════╝╚══════╝ ╚═════╝ ╚═╝  ╚═══╝{RESET}

{CYAN}    ╔═══════════════════════════════════════════════════════════════════════════╗
    ║{"Multimodal Robustness Benchmark":^75}║
    ║{"Text, images, audio, video, time series and recorded sensor data":^75}║
    ╚═══════════════════════════════════════════════════════════════════════════╝{RESET}
    """
    print(banner)


def cmd_init(args):
    """The wizard and flags create identical projects through the shared kernel."""
    if getattr(args, "yes", False):
        return cmd_init_noninteractive(args)
    if getattr(args, "evaluation_mode", None) == "batch":
        return _cmd_init_legacy(args)
    from chameleon.models.providers import PROVIDER_SPECS, provider_name
    prepared = argparse.Namespace(**vars(args))

    def prompt(label, current=None, default=None):
        if current is not None:
            return current
        suffix = f" [{default}]" if default is not None else ""
        value = input(f"{label}{suffix}: ").strip()
        if value.lower() in {"q", "quit", "exit"}:
            raise KeyboardInterrupt
        return value or (default if default is not None else "")

    try:
        print("Create a Chameleon benchmark. Enter q to cancel. No model requests are made during setup.")
        prepared.name = validate_project_name(prompt("Project name", args.name))
        supported = CLI_MODALITIES
        prepared.modality = prompt("Modality (" + ", ".join(supported) + ")", args.modality, "text")
        if prepared.modality not in supported:
            raise ValidationError("Choose an available modality: " + ", ".join(supported))
        if not args.data:
            source = prompt("Questions manifest path (CSV, TSV, JSON, JSONL, or XLSX)")
            if not source:
                raise ValidationError("Provide a questions manifest.")
            prepared.data = [Path(source).expanduser()]
        supported_providers = [name for name in PROVIDER_SPECS if name != "python"]
        if getattr(args, "local_server", None):
            from chameleon.cli.journeys import apply_local_preset
            prepared.provider, prepared.base_url = apply_local_preset(args.provider, args.base_url, args.local_server)
        else:
            prepared.provider = provider_name(prompt("Provider (" + ", ".join(supported_providers) + ")", args.provider, "openai"))
        media_server = getattr(args, "local_server", None) == "media"
        if media_server:
            from chameleon.preflight import media_preset_model
            prepared.model = media_preset_model(prepared.modality, args.model)
            print(f"Using {prepared.model} at {prepared.base_url}")
        else:
            prepared.model = validate_model_name(prompt("Exact model ID", args.model))
        if prepared.provider == "openai-compatible":
            prepared.base_url = prompt("OpenAI-compatible server URL", prepared.base_url, "http://localhost:1234/v1")
        default_levels, default_variants = distortion_preset(args.preset, media_server=media_server)
        prepared.miu = prompt("μ levels (list, range, or random:COUNT)", args.miu, ",".join(map(str, default_levels)))
        prepared.distortions_per_question = validate_integer(prompt("N: variants per question per nonzero μ", args.distortions_per_question, str(default_variants)), min_val=1)
        prepared.axis = prompt("Distortion axis (question, media, joint)", args.axis, "media" if media_server else "question") if prepared.modality != "text" else "question"
        if prepared.axis not in {"question", "media", "joint"}:
            raise ValidationError("Choose question, media, or joint for the distortion axis.")
        prepared.evaluation_mode = "direct"
        prepared.yes = True
        if prepared.axis == "media":
            print("Asset transformations run locally without calling a generator.")
        else:
            print("Use settings to choose a separate generator, transform, or seed.")
        if not get_yes_no("Create this project?", default=True):
            return 0
        return cmd_init_noninteractive(prepared)
    except (EOFError, KeyboardInterrupt):
        print("\nProject creation cancelled.")
        return 1
    except (ValueError, TypeError, ValidationError) as exc:
        print(f"Could not create project. {exc}", file=sys.stderr)
        return 1


def _cmd_init_legacy(args):
    """Initialize a new project through the wizard or from supplied inputs."""
    if getattr(args, "yes", False):
        return cmd_init_noninteractive(args)
    if getattr(args, "data", None):
        print("Use --data with --name, --model, and --yes. See chameleon init --help.", file=sys.stderr)
        return 1
    if any(getattr(args, option, None) is not None for option in ("base_url", "evaluation_mode", "provider", "api_key_env")):
        print("Use --base-url, --provider, --api-key-env, and --evaluation-mode with --yes. See chameleon init --help.", file=sys.stderr)
        return 1

    print_banner()
    print("📁 Creating a new evaluation project\n")
    print("   (Enter 'q' at any prompt to quit)\n")
    
    projects_dir = Path(args.projects_dir)
    
    try:
        # ===== 1. PROJECT NAME =====
        print("─" * 50)
        print("📝 STEP 1: Project Name")
        print("─" * 50)
        
        if args.name:
            project_name = validate_project_name(args.name)
            project_path = projects_dir / project_name
            if project_path.exists():
                print(f"Project already exists at {project_path}. Choose another --name.", file=sys.stderr)
                return 1
            print(f"   Using provided name: {project_name}")
        else:
            while True:
                project_name = get_validated_input(
                    "\n   Enter project name: ",
                    validate_project_name,
                    "Invalid project name",
                    confirm=True
                )
                
                # Check if project exists
                project_path = projects_dir / project_name
                if project_path.exists():
                    print(f"   ❌ Project '{project_name}' already exists at {project_path}")
                    if not get_yes_no("   Try a different name?", default=True):
                        return 1
                else:
                    break
        
        # ===== 2. MODALITY =====
        print("\n" + "─" * 50)
        print("📊 STEP 2: Input Modality")
        print("─" * 50)
        
        if args.modality:
            modality = Modality(args.modality)
            print(f"   Using provided modality: {modality.value}")
        else:
            modality_choices = CLI_MODALITIES
            modality_str = get_choice(
                "\n   Select input modality:",
                modality_choices,
                default="text"
            )
            modality = Modality(modality_str)
            
            confirmed, _ = confirm_input("Modality", modality.value)
            if not confirmed:
                modality_str = get_choice("\n   Select input modality:", modality_choices)
                modality = Modality(modality_str)
        
        # ===== 3. VENDOR & MODEL =====
        print("\n" + "─" * 50)
        print("🤖 STEP 3: Target Model Configuration")
        print("─" * 50)
        
        # Model suggestions by vendor (updated Dec 2025)
        model_suggestions = {
            "openai": ["gpt-5.1", "gpt-5-mini", "gpt-4.1", "gpt-4o", "gpt-4o-mini", "o3", "o4-mini"],
            "anthropic": ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5", "claude-opus-4-1"],
            "google": ["gemini-2.0-flash-exp", "gemini-1.5-pro", "gemini-1.5-flash"],
            "mistral": ["mistral-large-latest", "mistral-small-latest", "codestral-latest", "open-mistral-7b"],
            "local": ["mistralai/Mistral-7B-Instruct-v0.2", "meta-llama/Llama-3.1-8B-Instruct", "custom"],
            "ollama": ["llama3.2", "mistral", "codellama", "phi3", "custom"],
        }
        
        # Get vendor
        if args.backend:
            vendor = args.backend
            print(f"   Using provided vendor: {vendor}")
        else:
            vendor_choices = ["openai", "anthropic", "google", "mistral", "local", "ollama"]
            vendor = get_choice_with_skip(
                "\n   Select model vendor (or press Enter for default):",
                vendor_choices,
                default="openai",
                allow_skip=True,
                confirm=True
            )
        
        # Get model name - with live API lookup
        target_api_key = None  # Will store key for later use (defined here for scope)
        
        if args.model:
            model_name = args.model
            print(f"   Using provided model: {model_name}")
        else:
            suggestions = model_suggestions.get(vendor, ["custom"])
            
            # Try to fetch latest models via API
            fetched_models = None
            existing_key = os.getenv(f"{vendor.upper()}_API_KEY")
            
            # If no key in environment, ask user for one to fetch models
            if not existing_key and vendor in ["openai", "mistral"]:
                print(f"\n   💡 To fetch the latest {vendor} models, we need an API key.")
                has_key = get_yes_no(f"   Do you have a {vendor.upper()} API key?", default=True)
                
                if has_key:
                    key_input = input(f"   Enter {vendor.upper()}_API_KEY: ").strip()
                    if key_input:
                        existing_key = key_input
                        target_api_key = key_input  # Save for later
                        print(f"   ✓ Key received")
            
            if existing_key and vendor in ["openai", "mistral"]:
                print(f"\n   🔄 Fetching latest {vendor} models from API...")
                try:
                    if vendor == "openai":
                        import openai
                        client = openai.OpenAI(api_key=existing_key)
                        models_response = client.models.list()
                        
                        # Filter to CHAT models only (exclude moderation, embedding, whisper, tts, dall-e)
                        excluded = ['moderation', 'embedding', 'whisper', 'tts', 'dall-e', 'davinci', 'babbage', 'curie', 'ada']
                        chat_models = []
                        for m in models_response.data:
                            model_id = m.id.lower()
                            # Include GPT and o-series reasoning models
                            if ('gpt-' in model_id or model_id.startswith('o1') or model_id.startswith('o3') or model_id.startswith('o4')):
                                # Exclude non-chat variants
                                if not any(ex in model_id for ex in excluded):
                                    chat_models.append(m.id)
                        
                        # Smart sort: gpt-5 > gpt-4 > o-series, newest first
                        def model_sort_key(name):
                            n = name.lower()
                            if 'gpt-5' in n: return (0, name)
                            if 'gpt-4o' in n and 'mini' not in n: return (1, name)
                            if 'gpt-4o-mini' in n: return (2, name)
                            if 'gpt-4' in n: return (3, name)
                            if n.startswith('o4'): return (4, name)
                            if n.startswith('o3'): return (5, name)
                            if n.startswith('o1'): return (6, name)
                            if 'gpt-3' in n: return (7, name)
                            return (8, name)
                        
                        fetched_models = sorted(chat_models, key=model_sort_key)[:15]
                        
                    elif vendor == "mistral":
                        from mistralai import Mistral
                        client = Mistral(api_key=existing_key)
                        models_response = client.models.list()
                        # Filter to main models (exclude embeddings)
                        chat_models = [m.id for m in models_response.data if 'embed' not in m.id.lower()]
                        fetched_models = sorted(chat_models)[:15]
                    
                    if fetched_models:
                        print(f"   ✅ Found {len(fetched_models)} chat models from {vendor} API (live)")
                        suggestions = fetched_models
                except Exception as e:
                    print(f"   ⚠️ Could not fetch models: {e}")
                    print(f"   📋 Using known models list")
            elif vendor not in ["openai", "mistral"]:
                # For other vendors, offer to check docs
                print(f"\n   Would you like to check the latest {vendor} models from their docs?")
                use_browser = get_yes_no("   Open docs URL?", default=False)
                
                if use_browser:
                    url = get_vendor_models_url(vendor)
                    if url:
                        print(f"\n   🌐 Check: {url}")
                        print(f"   📋 Using known models list below:")
            
            # Show models in a nice list
            print(f"\n   Available {vendor} models:")
            for i, model in enumerate(suggestions[:8], 1):
                default_mark = " ← default" if i == 1 else ""
                print(f"      {i}. {model}{default_mark}")
            
            if len(suggestions) > 8:
                print(f"      ... and {len(suggestions) - 8} more")
            
            print(f"\n   Press Enter for default: {suggestions[0]}")
            print(f"   Or type a custom model name")
            
            model_name = get_validated_input_with_default(
                f"\n   Enter model name or number: ",
                lambda x: suggestions[int(x)-1] if x.isdigit() and 1 <= int(x) <= len(suggestions) else validate_model_name(x),
                suggestions[0],
                "Invalid model name",
                confirm=True
            )
            
            # If model not in known list, try fuzzy matching
            if model_name not in suggestions and model_name != suggestions[0]:
                # Fuzzy match: normalize and find closest
                def normalize(s):
                    return s.lower().replace('-', '').replace('_', '').replace('.', '').replace(' ', '')
                
                input_norm = normalize(model_name)
                best_match = None
                best_score = 0
                
                for s in suggestions:
                    s_norm = normalize(s)
                    # Check if input is substring or very similar
                    if input_norm in s_norm or s_norm in input_norm:
                        score = len(set(input_norm) & set(s_norm)) / max(len(input_norm), len(s_norm))
                        if score > best_score:
                            best_score = score
                            best_match = s
                    # Also check character overlap
                    overlap = len(set(input_norm) & set(s_norm)) / max(len(input_norm), len(s_norm))
                    if overlap > 0.7 and overlap > best_score:
                        best_score = overlap
                        best_match = s
                
                if best_match and best_score > 0.5:
                    print(f"\n   🔍 '{model_name}' not found. Did you mean '{best_match}'?")
                    use_suggestion = get_yes_no(f"   Use '{best_match}' instead?", default=True)
                    if use_suggestion:
                        model_name = best_match
                        print(f"   ✓ Using: {model_name}")
                    else:
                        print(f"\n   ℹ️ Keeping '{model_name}' as entered.")
                else:
                    print(f"\n   ℹ️ '{model_name}' is not in our known models list.")
                    search_for_it = get_yes_no("   Would you like to search for this model online?", default=False)
                    
                    if search_for_it:
                        search_url = get_search_url(f"{vendor} {model_name} API model")
                        print(f"\n   🔍 Search URL: {search_url}")
                        print(f"   📄 HuggingFace: {get_huggingface_search_url(model_name)}")
                        
                        keep_model = get_yes_no(f"\n   Continue with '{model_name}'?", default=True)
                        if not keep_model:
                            model_name = get_validated_input(
                                "\n   Enter correct model name: ",
                                validate_model_name,
                                "Invalid model name",
                                confirm=True
                            )
        
        # Map vendor to backend type
        vendor_to_backend = {
            "openai": BackendType.OPENAI,
            "anthropic": BackendType.ANTHROPIC,
            "google": BackendType.GOOGLE,
            "mistral": BackendType.MISTRAL,
            "local": BackendType.CUDA_LOCAL,
            "ollama": BackendType.OLLAMA,
        }
        backend_type = vendor_to_backend.get(vendor, BackendType.OPENAI)
        
        # ===== 4. DISTORTION SETTINGS =====
        print("\n" + "─" * 50)
        print("🔧 STEP 4: Distortion Settings")
        print("─" * 50)
        
        # Miu values
        print("\n   Miu (μ) values control distortion intensity (0.0 = none, 1.0 = max)")
        print("   Format: comma-separated values (0.1, 0.3, 0.5)")
        print("           or range with step (0.0-0.9:0.1)")
        default_miu, default_variants = distortion_preset(getattr(args, "preset", None) or "full")
        print(f"   Press Enter for default: {', '.join(map(str, default_miu))}")
        
        if hasattr(args, 'miu') and args.miu:
            miu_values = validate_miu_values(args.miu, seed=getattr(args, "mu_seed", 42))
        else:
            miu_values = get_validated_input_with_default(
                "\n   Enter miu values: ",
                lambda x: validate_miu_values(x),
                default_miu,
                "Invalid miu format",
                confirm=True
            )
        
        print(f"   ✓ Miu values: {miu_values}")
        
        # Distortions per question
        print("\n   How many distortion variants per question per miu level?")
        print(f"   Press Enter for default: {default_variants}")
        
        if getattr(args, "distortions_per_question", None) is not None:
            distortions_per_question = validate_integer(args.distortions_per_question, min_val=1)
        else:
            distortions_per_question = get_validated_input_with_default(
                "   Enter distortions per question: ",
                lambda x: validate_integer(x, min_val=1),
                default_variants,
                "Invalid number (must be a positive integer)",
                confirm=True
            )
        
        print(f"   ✓ Distortions per question: {distortions_per_question}")
        
        # ===== 4b. DISTORTION ENGINE =====
        print("\n" + "─" * 50)
        print("⚙️ STEP 4b: Distortion Engine Configuration")
        print("─" * 50)
        
        print("\n   Choose how to run the distortion generation engine:")
        engine_type_choices = ["api", "local", "ollama"]
        engine_type = get_choice_with_skip(
            "\n   Distortion engine type:",
            engine_type_choices,
            default="api",
            confirm=True
        )
        
        # Configure based on engine type
        distortion_engine_config = {
            "engine_type": engine_type,
        }
        
        if engine_type == "api":
            print("\n   Using cloud API for distortion generation")
            api_vendor_choices = ["mistral", "openai", "anthropic", "google"]
            dist_vendor = get_choice_with_skip(
                "\n   Select API vendor for distortion:",
                api_vendor_choices,
                default="mistral",
                confirm=True
            )
            
            dist_model_suggestions = {
                "mistral": ["mistral-large-latest", "mistral-small-latest", "codestral-latest", "open-mistral-nemo"],
                "openai": ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"],
                "anthropic": ["claude-3-5-haiku-latest", "claude-3-haiku-20240307"],
                "google": ["gemini-1.5-flash", "gemini-1.5-pro"],
            }
            
            suggestions = dist_model_suggestions.get(dist_vendor, ["custom"])
            
            print(f"\n   Available {dist_vendor.title()} models for distortion:")
            for i, model in enumerate(suggestions, 1):
                default_marker = " ← default" if i == 1 else ""
                print(f"      {i}. {model}{default_marker}")
            
            print(f"\n   Enter number (1-{len(suggestions)}), model name, or press Enter for default")
            
            model_input = input(f"   Model: ").strip()
            
            if not model_input:
                dist_model = suggestions[0]
            elif model_input.isdigit() and 1 <= int(model_input) <= len(suggestions):
                dist_model = suggestions[int(model_input) - 1]
            else:
                dist_model = model_input
            
            print(f"   ✓ Selected: {dist_model}")
            
            distortion_engine_config.update({
                "vendor": dist_vendor,
                "model_name": dist_model,
                "api_key_env_var": f"{dist_vendor.upper()}_API_KEY",
            })
            
        elif engine_type == "local":
            print("\n   Using local model for distortion generation")
            print("   This uses HuggingFace transformers with GPU acceleration")
            
            local_model_choices = [
                "mistralai/Mistral-7B-Instruct-v0.2",
                "meta-llama/Llama-3-8B-Instruct",
                "microsoft/Phi-3-mini-4k-instruct",
                "custom"
            ]
            
            dist_model = get_choice_with_skip(
                "\n   Select local model:",
                local_model_choices,
                default="mistralai/Mistral-7B-Instruct-v0.2",
                confirm=True
            )
            
            if dist_model == "custom":
                dist_model = get_validated_input(
                    "\n   Enter HuggingFace model ID or local path: ",
                    validate_model_name,
                    "Invalid model path",
                    confirm=True
                )
            
            # Quantization option
            print("\n   Quantization reduces memory usage (recommended for large models)")
            quant_choices = ["none", "4bit", "8bit"]
            quantization = get_choice_with_skip(
                "\n   Select quantization:",
                quant_choices,
                default="4bit",
                confirm=False  # Don't need to confirm technical settings
            )
            
            distortion_engine_config.update({
                "vendor": "huggingface",
                "model_name": dist_model,
                "quantization": None if quantization == "none" else quantization,
                "use_gpu": True,
                "device": "auto",
            })
            
        elif engine_type == "ollama":
            print("\n   Using Ollama for local inference")
            print("   Make sure Ollama is running: ollama serve")
            
            ollama_models = ["mistral", "llama3", "codellama", "phi3", "custom"]
            dist_model = get_choice_with_skip(
                "\n   Select Ollama model:",
                ollama_models,
                default="mistral",
                confirm=True
            )
            
            if dist_model == "custom":
                dist_model = get_validated_input(
                    "\n   Enter Ollama model name: ",
                    validate_model_name,
                    "Invalid model name",
                    confirm=True
                )
            
            distortion_engine_config.update({
                "vendor": "ollama",
                "model_name": dist_model,
                "api_base_url": "http://localhost:11434",
            })
        
        print(f"\n   ✓ Distortion engine: {engine_type} / {distortion_engine_config.get('model_name', 'default')}")
        
        # ===== 5. DISTORTION ENGINE API KEY (if API mode) =====
        distortion_api_key = None
        if engine_type == "api":
            dist_vendor = distortion_engine_config.get("vendor", "mistral")
            dist_env_var = f"{dist_vendor.upper()}_API_KEY"
            
            print("\n" + "─" * 50)
            print("🔑 STEP 5a: Distortion Engine API Key")
            print("─" * 50)
            
            existing_dist_key = os.getenv(dist_env_var)
            
            if existing_dist_key:
                print(f"\n   Found existing {dist_env_var} in environment.")
                use_existing = get_yes_no(f"   Use existing key?", default=True)
                if use_existing:
                    distortion_api_key = existing_dist_key
                    print("   ✓ Using existing API key")
            
            if not distortion_api_key:
                print(f"\n   Enter your {dist_vendor.title()} API key for distortion generation")
                print("   (This will be stored in the project's .env file)")
                print("   (Press Enter to skip - you can add it later)")
                
                try:
                    raw_key = input(f"   {dist_env_var}: ").strip()
                    if raw_key:
                        distortion_api_key = raw_key
                        print("   ✓ API key saved")
                    else:
                        print("   ⏭️ Skipping - add it later to .env")
                except Exception as e:
                    print(f"   ⚠️ {e} - you can add it later to .env file")
        
        # ===== 5b. TARGET MODEL API KEY =====
        print("\n" + "─" * 50)
        print("🔑 STEP 5b: Target Model API Key")
        print("─" * 50)
        
        api_key = None
        env_var_name = f"{vendor.upper()}_API_KEY"
        existing_key = os.getenv(env_var_name)
        
        # Check if we already collected this key when fetching models
        if target_api_key:
            print(f"\n   ✓ Using API key from model fetch step")
            api_key = target_api_key
        # If distortion vendor same as target vendor and we already have key
        elif distortion_api_key and distortion_engine_config.get("vendor") == vendor:
            print(f"\n   Same vendor as distortion engine ({vendor})")
            api_key = distortion_api_key
            print("   ✓ Using same API key")
        elif existing_key:
            print(f"\n   Found existing {env_var_name} in environment.")
            use_existing = get_yes_no(f"   Use existing key?", default=True)
            if use_existing:
                api_key = existing_key
                print("   ✓ Using existing API key")
        
        if not api_key and vendor not in ["local", "ollama", "dummy"]:
            print(f"\n   Enter your {vendor.title()} API key for model evaluation")
            print("   (This will be stored in the project's .env file)")
            print("   (Press Enter to skip - you can add it later to .env file)")
            
            try:
                raw_key = input(f"   {env_var_name}: ").strip()
                if raw_key:
                    api_key = raw_key
                    print("   ✓ API key saved")
                else:
                    print("   ⏭️ Skipping API key - add it later to .env")
            except Exception as e:
                print(f"   ⚠️ {e} - you can add it later to .env file")
        
        # ===== 6. DESCRIPTION =====
        print("\n" + "─" * 50)
        print("📝 STEP 6: Project Description (optional)")
        print("─" * 50)
        
        description = args.description or input("\n   Enter description (or press Enter to skip): ").strip()
        
        # ===== SUMMARY & CONFIRMATION =====
        # Format distortion engine info for display
        dist_engine_display = f"{distortion_engine_config.get('engine_type', 'local')} / {distortion_engine_config.get('model_name', 'mistral-7b')}"
        
        print("\n" + "═" * 50)
        print("📋 PROJECT CONFIGURATION SUMMARY")
        print("═" * 50)
        print(f"""
   Project Name:          {project_name}
   Modality:              {modality.value}
   
   TARGET MODEL:
   Vendor:                {vendor}
   Model:                 {model_name}
   Backend:               {backend_type.value}
   
   DISTORTION SETTINGS:
   Miu Values:            {miu_values}
   Distortions/Question:  {distortions_per_question}
   Distortion Engine:     {dist_engine_display}
   
   API Key:               {'✓ Configured' if api_key else '✗ Not set'}
   Description:           {description or '(none)'}
        """)
        
        # Allow user to modify settings before creation
        while True:
            response = get_yes_no("\n   Create project with these settings?", default=True)
            
            if response:
                break  # User confirmed, proceed with creation
            
            # User said no - ask what to change
            print("\n   What would you like to change?")
            change_options = [
                "project_name",
                "modality", 
                "vendor",
                "model",
                "miu_values",
                "distortions_per_question",
                "distortion_engine",
                "api_key",
                "description",
                "cancel"
            ]
            
            for i, opt in enumerate(change_options, 1):
                display_name = opt.replace("_", " ").title()
                print(f"   {i}. {display_name}")
            
            choice = input("\n   Enter number or name: ").strip().lower()
            
            # Parse choice
            try:
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(change_options):
                    choice = change_options[choice_idx]
            except ValueError:
                # Try matching by name
                choice = choice.replace(" ", "_")
            
            if choice == "cancel":
                print("\n   ❌ Project creation cancelled.")
                return 1
            
            elif choice == "project_name":
                while True:
                    project_name = get_validated_input(
                        "\n   Enter new project name: ",
                        validate_project_name,
                        "Invalid project name",
                        confirm=True
                    )
                    project_path = projects_dir / project_name
                    if project_path.exists():
                        print(f"   ❌ Project '{project_name}' already exists")
                    else:
                        break
            
            elif choice == "modality":
                modality_choices = CLI_MODALITIES
                modality_str = get_choice("\n   Select input modality:", modality_choices)
                modality = Modality(modality_str)
            
            elif choice == "vendor":
                vendor_choices = ["openai", "anthropic", "google", "mistral", "local", "ollama"]
                vendor = get_choice("\n   Select model vendor:", vendor_choices)
                
                # Update backend type
                vendor_to_backend = {
                    "openai": BackendType.OPENAI,
                    "anthropic": BackendType.ANTHROPIC,
                    "google": BackendType.OPENAI,
                    "mistral": BackendType.OPENAI,
                    "local": BackendType.CUDA_LOCAL,
                    "ollama": BackendType.OLLAMA,
                }
                backend_type = vendor_to_backend.get(vendor, BackendType.OPENAI)
                
                # Update env var name
                env_var_name = f"{vendor.upper()}_API_KEY"
            
            elif choice == "model":
                model_suggestions = {
                    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "o1-preview"],
                    "anthropic": ["claude-3-5-sonnet-20241022", "claude-3-opus-20240229"],
                    "google": ["gemini-1.5-pro", "gemini-1.5-flash"],
                    "mistral": ["mistral-large-latest", "mistral-medium"],
                    "local": ["mistral-7b-instruct-v0.3", "llama-3.1-8b", "phi-3-mini"],
                    "ollama": ["llama3", "mistral", "codellama"],
                }
                suggestions = model_suggestions.get(vendor, ["custom"])
                print(f"\n   Common {vendor} models: {', '.join(suggestions[:4])}")
                
                model_name = get_validated_input(
                    f"\n   Enter model name: ",
                    validate_model_name,
                    "Invalid model name",
                    confirm=True
                )
            
            elif choice == "miu_values":
                print("\n   Format: comma-separated (0.1, 0.3, 0.5) or range (0.0-0.9:0.1)")
                miu_values = get_validated_input(
                    "   Enter miu values: ",
                    validate_miu_values,
                    "Invalid miu format",
                    confirm=True
                )
            
            elif choice == "distortions_per_question":
                distortions_per_question = get_validated_input(
                    "\n   Enter distortions per question: ",
                    lambda x: validate_integer(x, min_val=1),
                    "Invalid number",
                    confirm=True
                )
            
            elif choice == "api_key":
                env_var_name = f"{vendor.upper()}_API_KEY"
                print(f"\n   Enter your {vendor.title()} API key")
                try:
                    raw_key = input(f"   {env_var_name}: ").strip()
                    if raw_key:
                        api_key = validate_api_key(raw_key)
                    else:
                        api_key = None
                        print("   ⏭️ API key cleared")
                except ValidationError as e:
                    print(f"   ⚠️ {e}")
            
            elif choice == "distortion_engine":
                print("\n   Reconfigure distortion engine:")
                engine_type_choices = ["api", "local", "ollama"]
                engine_type = get_choice_with_skip(
                    "\n   Distortion engine type:",
                    engine_type_choices,
                    default="api",
                    confirm=True
                )
                
                distortion_engine_config = {"engine_type": engine_type}
                
                if engine_type == "api":
                    api_vendor_choices = ["mistral", "openai", "anthropic", "google"]
                    dist_vendor = get_choice_with_skip(
                        "\n   Select API vendor:",
                        api_vendor_choices,
                        default="mistral",
                        confirm=True
                    )
                    dist_model = get_validated_input(
                        "\n   Enter model name: ",
                        validate_model_name,
                        "Invalid model name",
                        confirm=True
                    )
                    distortion_engine_config.update({
                        "vendor": dist_vendor,
                        "model_name": dist_model,
                        "api_key_env_var": f"{dist_vendor.upper()}_API_KEY",
                    })
                elif engine_type == "local":
                    dist_model = get_validated_input(
                        "\n   Enter HuggingFace model ID: ",
                        validate_model_name,
                        "Invalid model ID",
                        confirm=True
                    )
                    distortion_engine_config.update({
                        "vendor": "huggingface",
                        "model_name": dist_model,
                        "use_gpu": True,
                    })
                elif engine_type == "ollama":
                    dist_model = get_validated_input(
                        "\n   Enter Ollama model name: ",
                        validate_model_name,
                        "Invalid model name",
                        confirm=True
                    )
                    distortion_engine_config.update({
                        "vendor": "ollama",
                        "model_name": dist_model,
                        "api_base_url": "http://localhost:11434",
                    })
            
            elif choice == "description":
                description = input("\n   Enter new description: ").strip()
            
            else:
                print(f"   ❌ Unknown option: {choice}")
                continue
            
            # Show updated summary
            dist_engine_display = f"{distortion_engine_config.get('engine_type', 'local')} / {distortion_engine_config.get('model_name', 'mistral-7b')}"
            
            print("\n" + "═" * 50)
            print("📋 UPDATED CONFIGURATION")
            print("═" * 50)
            print(f"""
   Project Name:          {project_name}
   Modality:              {modality.value}
   
   TARGET MODEL:
   Vendor:                {vendor}
   Model:                 {model_name}
   Backend:               {backend_type.value}
   
   DISTORTION SETTINGS:
   Miu Values:            {miu_values}
   Distortions/Question:  {distortions_per_question}
   Distortion Engine:     {dist_engine_display}
   
   API Key:               {'✓ Configured' if api_key else '✗ Not set'}
   Description:           {description or '(none)'}
            """)
        
        # ===== CREATE PROJECT =====
        print(f"\n🚀 Creating project '{project_name}'...")
        
        project = Project.create(
            name=project_name,
            modality=modality,
            model_name=model_name,
            backend_type=backend_type,
            base_dir=projects_dir,
            description=description,
            distortion_levels=miu_values,
            distortions_per_question=distortions_per_question,
        )
        
        write_user_config(project, vendor, distortion_engine_config)
        
        # Create .env file with API keys
        env_path = project.project_dir / ".env"
        with open(env_path, 'w', encoding='utf-8') as f:
            f.write(f"# API Keys for {project_name}\n\n")
            
            # Distortion engine API key
            dist_vendor = distortion_engine_config.get("vendor", "")
            if distortion_engine_config.get("engine_type") == "api" and dist_vendor:
                dist_env_var = f"{dist_vendor.upper()}_API_KEY"
                f.write(f"# Distortion Engine ({dist_vendor})\n")
                f.write(f"{dist_env_var}={distortion_api_key or ''}\n\n")
            
            # Target model API key (if different vendor)
            if vendor not in ["local", "ollama", "dummy"]:
                # Don't duplicate if same vendor as distortion engine
                if vendor != dist_vendor or distortion_engine_config.get("engine_type") != "api":
                    f.write(f"# Target Model ({vendor})\n")
                    f.write(f"{env_var_name}={api_key or ''}\n")
        
        keys_configured = []
        if distortion_api_key:
            keys_configured.append(f"{dist_vendor.upper()}_API_KEY")
        if api_key and (vendor != dist_vendor or distortion_engine_config.get("engine_type") != "api"):
            keys_configured.append(env_var_name)
        
        if keys_configured:
            print(f"   ✓ Created .env file with: {', '.join(keys_configured)}")
        else:
            print(f"   ✓ Created .env file (add API keys manually)")
        
        # Create .gitignore to protect .env
        gitignore_path = project.project_dir / ".gitignore"
        with open(gitignore_path, 'w', encoding='utf-8') as f:
            f.write("# Ignore sensitive files\n")
            f.write(".env\n")
            f.write("*.log\n")
            f.write("__pycache__/\n")
        
        print(f"\n✅ Project created successfully!")
        print(f"\n📁 Project structure:")
        print(f"   {project.project_dir}/")
        print(f"   ├── original_data/    # Place your original data here")
        print(f"   ├── distorted_data/   # Distorted versions will be stored here")
        print(f"   ├── results/          # Model outputs from evaluations")
        print(f"   ├── analysis/         # Analysis outputs and reports")
        print(f"   ├── config.yaml       # Project configuration")
        print(f"   ├── .env              # API keys (git-ignored)")
        print(f"   ├── .gitignore")
        print(f"   ├── project_config.yaml")
        print(f"   └── README.md")
        
        # ===== 7. FILE UPLOAD =====
        print(f"\n🎯 Project created! Now let's add your data.")
        
        upload_now = get_yes_no("\n   Would you like to upload your data files now?", default=True)
        
        if upload_now:
            files_uploaded = run_file_upload_flow(project.project_dir)
            
            if files_uploaded:
                print(f"\n✅ Data uploaded successfully!")
        else:
            print(f"\nAdd your data to {project.original_data_dir}")

        print(f"\n📋 Next steps:")
        for command in ("validate", "doctor", "distort", "evaluate", "analyze"):
            print(f"   {project_command(command, project_name, projects_dir)}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n   ❌ Project creation cancelled by user.")
        return 1
    except ValidationError as e:
        print(f"\n   ❌ Validation error: {e}")
        return 1
    except EOFError:
        print("\nInteractive input ended. For scripted setup, use --name, --model, --data, and --yes.", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"\n❌ Failed to create project: {e}")
        import traceback
        traceback.print_exc()
        return 1


def cmd_list(args):
    """List all projects."""
    print_banner()
    print("📁 Available Projects\n")
    
    projects_dir = Path(args.projects_dir)
    projects = list_projects(projects_dir)
    
    if not projects:
        print("   No projects found.")
        print(f"\n💡 Create a new project with: python cli.py init")
        return 0
    
    for project in projects:
        status_icon = "✅" if project.get("exists") else "❌"
        name = project.get("name", "Unknown")
        
        if "error" in project:
            print(f"   {status_icon} {name} (Error: {project['error']})")
        else:
            config = project.get("config", {})
            project_path = projects_dir / name
            settings = None
            if config.get("backend_type") != "dummy":
                # The editable configuration is authoritative after settings changes.
                # list_projects supplies discovery metadata, not the effective run design.
                try:
                    from chameleon.kernel import BenchmarkKernel
                    kernel = BenchmarkKernel(projects_dir)
                    settings = kernel.get_settings(kernel.load_project(name))
                    config = {
                        **config,
                        "modality": settings["modality"],
                        "target_model": {
                            "vendor": settings["target"]["provider"],
                            "name": settings["target"]["model"],
                        },
                        "distortion_config": {
                            "miu_values": settings["levels"],
                            "distortions_per_question": settings["variants"],
                            "engine": {
                                "vendor": settings["generator"]["provider"],
                                "model_name": settings["generator"]["model"],
                            },
                        },
                    }
                except (OSError, ValueError, TypeError, NotImplementedError) as exc:
                    print(f"   Could not load effective settings for {name}: {exc}")
                    continue

            # Target model info (check both formats for backwards compatibility)
            target_model = config.get("target_model", {})
            target_vendor = target_model.get("vendor", config.get("backend_type", "unknown"))
            target_name = target_model.get("name", config.get("model_name", "unknown"))
            
            # Distortion model info (check both distortion_config and distortion keys)
            distortion = config.get("distortion_config", config.get("distortion", {}))
            distortion_engine = distortion.get("engine", {})
            distortion_model = distortion_engine.get("model_name", "mistral-large-latest")
            distortion_vendor = distortion_engine.get("vendor", "mistral")
            miu_values = distortion.get("miu_values", [])
            dpq = distortion.get("distortions_per_question", 10)
            
            # Format miu values nicely
            if miu_values:
                miu_str = ", ".join([str(m) for m in miu_values])
            else:
                miu_str = "N/A"
            
            print(f"\n{'='*70}")
            print(f"   {status_icon} {name}")
            print(f"{'='*70}")
            
            # ── Configuration Metadata ──
            print(f"\n   ┌─ Configuration")
            print(f"   │  📂 Path: {project_path}")
            print(f"   │  📝 Description: {config.get('description', 'N/A')}")
            print(f"   │  🎨 Modality: {config.get('modality', 'text')}")
            print(f"   │")
            print(f"   │  🎯 Target Model")
            print(f"   │     • Vendor: {target_vendor}")
            print(f"   │     • Model: {target_name}")
            print(f"   │")
            engine_type = distortion_engine.get('engine_type', 'api')
            print(f"   │  🔀 Distortion Engine")
            if settings and settings["axis"] in ("media", "joint"):
                print(f"   │     • Local transform: {settings['transform']} (seed {settings['seed']})")
            if not settings or settings["axis"] != "media":
                print(f"   │     • Type: {engine_type.upper()}")
                print(f"   │     • Model: {distortion_vendor}/{distortion_model}")
            if engine_type == "local":
                # Only show local-specific settings for local engine
                print(f"   │     • Max Workers: {distortion_engine.get('max_workers', 4)}")
                print(f"   │     • Batch Size: {distortion_engine.get('batch_size', 8)}")
                if distortion_engine.get('model_path'):
                    print(f"   │     • Model Path: {distortion_engine.get('model_path')}")
            print(f"   │")
            print(f"   │  📊 Distortion Settings")
            print(f"   │     • Miu Values: [{miu_str}]")
            print(f"   │     • Distortions/Question: {dpq}")
            print(f"   │")
            
            # Metadata
            metadata = config.get('metadata', {})
            if metadata:
                print(f"   │  🕐 Metadata")
                print(f"   │     • Created: {metadata.get('created_at', 'N/A')}")
                print(f"   │     • Updated: {metadata.get('updated_at', 'N/A')}")
                print(f"   │     • Version: {metadata.get('version', 'N/A')}")
                print(f"   │")
            
            print(f"   └─────────────────────────────────")
            
            # ── Full Directory Tree ──
            print(f"\n   ┌─ Directory Structure")
            _print_tree(project_path, prefix="   │  ")
            print(f"   └─────────────────────────────────")
            
            print()
    
    return 0


def _print_tree(directory: Path, prefix: str = "", is_last: bool = True, max_depth: int = 4, current_depth: int = 0):
    """Print directory tree recursively."""
    if current_depth > max_depth:
        return
    
    if not directory.exists():
        return
    
    # Get all items, excluding hidden files and __pycache__
    items = sorted([
        item for item in directory.iterdir() 
        if not item.name.startswith('.') and item.name != '__pycache__'
    ], key=lambda x: (x.is_file(), x.name.lower()))
    
    for i, item in enumerate(items):
        is_last_item = (i == len(items) - 1)
        connector = "└── " if is_last_item else "├── "
        
        if item.is_file():
            # Get file size
            size = item.stat().st_size
            if size < 1024:
                size_str = f"{size} B"
            elif size < 1024 * 1024:
                size_str = f"{size / 1024:.1f} KB"
            else:
                size_str = f"{size / (1024 * 1024):.1f} MB"
            
            print(f"{prefix}{connector}📄 {item.name} ({size_str})")
        else:
            # Count items in subdirectory
            try:
                subitem_count = len(list(item.iterdir()))
            except PermissionError:
                subitem_count = "?"
            
            print(f"{prefix}{connector}📂 {item.name}/ ({subitem_count} items)")
            
            # Recurse into subdirectory
            new_prefix = prefix + ("    " if is_last_item else "│   ")
            _print_tree(item, new_prefix, is_last_item, max_depth, current_depth + 1)


def cmd_status(args):
    """Show actual shared settings, review progress, and report availability."""
    from chameleon.kernel import BenchmarkKernel
    from chameleon.core.experiment import validate_review_bindings
    from chameleon.cli.parity import project_request_plan
    try:
        kernel = BenchmarkKernel(args.projects_dir)
        project = kernel.load_project(args.project)
        settings = kernel.get_settings(project)
        status = {"project": project.config.project_name, "settings": settings,
                  "credential_file_present": (project.project_dir / ".env").is_file(), "files": {}}
        status["plan"] = project_request_plan(project, settings)
        status["runs"] = kernel.list_runs(project)
        from chameleon.operations import operation_status
        status["operation"] = operation_status(project)
        for name in Project.SUBDIRS:
            directory = project.project_dir / name
            status["files"][name] = sum(1 for path in directory.rglob("*") if path.is_file() and not path.name.startswith("."))
        if (project.distorted_data_dir / "distortions_complete.csv").is_file():
            rows = validate_review_bindings(kernel.load_variants(project))
            status["variants"] = {"rows": len(rows), "review": rows.semantic_review.value_counts().to_dict()}
        else:
            status["variants"] = {"rows": 0, "review": {}}
        try:
            status["latest_report"] = str(kernel.latest_report(project))
        except FileNotFoundError:
            status["latest_report"] = None
        if getattr(args, "json", False):
            print(json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            print(f"Project status: {project.config.project_name}")
            print(json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False))
            print(f"Inspect saved results with: {project_command('report', args.project, Path(args.projects_dir))}")
        return 0
    except (OSError, ValueError, TypeError, NotImplementedError) as exc:
        print(f"Could not load project status. {exc}", file=sys.stderr)
        return 1


def cmd_analyze(args):
    """Run comprehensive analysis on project results."""
    print_banner()
    
    project_name = args.project
    projects_dir = Path(args.projects_dir)
    project_path = projects_dir / project_name
    
    if not project_path.exists():
        print(f"❌ Project '{project_name}' not found")
        return 1
    
    try:
        project = Project.load(project_path)
        if project.get_user_config().get("target_model", {}).get("mode") == "direct":
            from chameleon.cli.parity import cmd_report
            report_args = argparse.Namespace(**vars(args))
            report_args.run, report_args.json, report_args.failures = None, False, 10
            return cmd_report(report_args)
        from chameleon.analysis import run_analysis
        
        result = run_analysis(project_name, str(projects_dir))
        
        return 0 if result.get("status") == "complete" else 1
        
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Install with: pip install matplotlib seaborn scipy statsmodels")
        return 1
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()
        return 1


def _run_project_distortions(args, project_path):
    """Use the same module dispatch as the dashboard, including media-only runs."""
    from chameleon.kernel import BenchmarkKernel
    from chameleon.cli.reporting import execution_observer
    kernel = BenchmarkKernel(project_path.parent)
    project = kernel.load_project(project_path.name)
    config = project.get_user_config()
    engine = config.get("distortion", {}).get("engine", {})
    settings = kernel.get_settings(project)
    media_only = settings["modality"] != "text" and settings["axis"] == "media"
    provider, base_url, key_name = generator_target_settings(
        engine, provider=getattr(args, "provider", None), base_url=getattr(args, "base_url", None),
        api_key_env=getattr(args, "api_key_env", None),
    )
    model_name = getattr(args, "model", None)
    if model_name is None:
        configured_provider, _, _ = generator_target_settings(engine)
        if provider == configured_provider:
            model_name = engine.get("model_name")
        elif provider == "mistral":
            model_name = "mistral-small-latest"
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValidationError("Supply --model with the exact model ID to use for paraphrasing.")
    api_key = None if media_only else project_api_key(project_path, key_name, provider=provider, base_url=base_url, vault=getattr(args, "vault", False))

    quiet = getattr(args, "json", False)
    observer, observation = execution_observer(quiet=quiet)
    if not quiet:
        print("Generating media variants locally" if media_only else f"Generating variants with {model_name} through {provider}", flush=True)
    import contextlib
    import io
    try:
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            result = kernel.generate_variants(
                project, model=model_name.strip(), api_key=api_key, provider=provider, base_url=base_url,
                event_callback=observer,
            )
    except KeyboardInterrupt as error:
        args.interrupted_run_id = getattr(error, "run_id", None) or observation["run_id"]
        raise
    if not media_only:
        kernel.configure(project, generator={"provider": provider, "model": model_name.strip(),
                                           "base_url": base_url, "api_key_env": key_name})
    return result


def cmd_distort(args):
    """Generate distortions for project data using the unified runner."""
    quiet = getattr(args, "json", False)
    if not quiet:
        print_banner()
    
    project_name = args.project
    projects_dir = Path(args.projects_dir)
    project_path = projects_dir / project_name
    
    if not project_path.exists():
        print(f"Project '{project_name}' not found", file=sys.stderr)
        return 1
    
    try:
        # Check for data
        original_data_dir = project_path / "original_data"
        from chameleon.cli.onboarding import _project_input_files
        data_files = _project_input_files(project_path)
        
        if not data_files:
            print(f"No data files found in {original_data_dir}. Import questions before generating variants.", file=sys.stderr)
            return 1
        
        if not quiet:
            print(f"\n📁 Data files found: {len(data_files)}")
            for f in data_files:
                print(f"   • {f.name}")
        
        # Confirm
        if quiet and not args.yes:
            raise ValidationError("Use --yes with --json to run generation without a prompt.")
        if not args.yes:
            proceed = get_yes_no("\n   Start distortion generation?", default=True)
            if not proceed:
                print("   Cancelled.")
                return 0
        
        result = _run_project_distortions(args, project_path)
        if quiet:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        if result.get("status") != "complete" or result.get("incomplete", 0):
            print("Distortion generation is incomplete. Review the saved progress and rerun the command.", file=sys.stderr)
            print(f"   {project_command('distort', project_name, projects_dir)}", file=sys.stderr)
            return 1
        
        if not quiet:
            print("\nReview the variants in the terminal or interface before evaluating the model.")
            print(f"   {project_command('review', project_name, projects_dir)}")
            print(f"   {project_command('ui', None, projects_dir)}")
            print(f"   {project_command('evaluate', project_name, projects_dir)}")
        
        return 0
        
    except KeyboardInterrupt:
        import shlex
        import subprocess
        options = []
        for flag, field in (("--provider", "provider"), ("--model", "model"), ("--base-url", "base_url"), ("--api-key-env", "api_key_env")):
            value = getattr(args, field, None)
            if value is not None:
                options.extend([flag, str(value)])
        if args.yes:
            options.append("--yes")
        if getattr(args, "vault", False):
            options.append("--vault")
        if quiet:
            options.append("--json")
        command = project_command("distort", project_name, projects_dir)
        if options:
            command += " " + (subprocess.list2cmdline(options) if os.name == "nt" else shlex.join(options))
        if quiet:
            print(json.dumps({"status": "interrupted", "run_id": getattr(args, "interrupted_run_id", None), "resume_command": command}, ensure_ascii=False))
        else:
            print("Generation interrupted. Continue from the last saved checkpoint with the same generator:", file=sys.stderr)
            print(command, file=sys.stderr)
        return 130
    except (ImportError, NotImplementedError, OSError, ValueError, ValidationError) as e:
        print(f"Could not generate distortions. {e}", file=sys.stderr)
        print(f"   {project_command('doctor', project_name, projects_dir)}", file=sys.stderr)
        return 1
    except Exception:
        print("Generation failed. Inspect runs --project NAME --logs --run RUN_ID and retry after checking the provider.", file=sys.stderr)
        return 1


def _cmd_evaluate_direct(args, project_path, target):
    """Run or resume an evaluation, keeping machine-readable output separate."""
    from chameleon.cli.reporting import execution_observer, export_reports, prepare_exports, render_report
    quiet = getattr(args, "json", False)
    if not (project_path / "distorted_data" / "distortions_complete.csv").is_file():
        print("Generate and review the variants before direct evaluation.", file=sys.stderr)
        for command in ("distort", "review"):
            print(f"   {project_command(command, project_path.name, project_path.parent)}", file=sys.stderr)
        return 1
    observer, state = execution_observer(quiet=quiet)
    provider = "openai"
    try:
        exports = prepare_exports(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Cannot export the requested report. {error}", file=sys.stderr)
        return 1
    try:
        from chameleon.kernel import BenchmarkKernel
        from chameleon.models.providers import PROVIDER_SPECS
        model_override = getattr(args, "model", None)
        model_name = model_override if model_override is not None else target.get("name", "")
        if not isinstance(model_name, str):
            raise ValidationError("Set the name of the model with --model or target_model.name in config.yaml.")
        model = validate_model_name(model_name)
        provider, base_url, key_name = direct_target_settings(
            target, provider=getattr(args, "provider", None), base_url=getattr(args, "base_url", None),
            api_key_env=getattr(args, "api_key_env", None),
        )
        api_key = project_api_key(project_path, key_name, provider=provider, base_url=base_url, vault=getattr(args, "vault", False))
        kernel = BenchmarkKernel(project_path.parent)
        project = kernel.load_project(project_path.name)
        resume = getattr(args, "resume", None)
        from chameleon.models.pricing import estimate_project, validate_estimate
        connection_overrides = {"target": {"provider": provider, "model": model, "base_url": base_url}}
        from chameleon.preflight import validate_media_connection
        validate_media_connection(connection_overrides["target"], project.config.modality, project=project)
        estimate_file = getattr(args, "estimate_file", None)
        if estimate_file is not None:
            quote = json.loads(Path(estimate_file).expanduser().read_text(encoding="utf-8"))
            quote = validate_estimate(project, quote, connection_overrides=connection_overrides)
        elif resume:
            quote = None  # Reuse the run's frozen quote; do not silently replace its prices.
        else:
            quote = estimate_project(project, connection_overrides=connection_overrides)
        if not quiet:
            print(f"Evaluating {model} with {PROVIDER_SPECS[provider]['label']}", flush=True)
            if resume:
                from chameleon.cli.reporting import render_run_status
                print("Resuming saved run; connection and experiment must match:")
                print(render_run_status(kernel.run_status(project, resume)))
            elif quote is not None:
                from chameleon.cli.reporting import render_estimate
                print(render_estimate(quote))
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
            paths = kernel.evaluate(
                project, model=model, base_url=base_url, api_key=api_key,
                progress_callback=lambda done, total: None, event_callback=observer, provider=provider,
                resume_run_id=resume, cost_estimate=quote, require_review=not getattr(args, "allow_unreviewed", False),
            )
        summary = json.loads(paths["score"].read_text(encoding="utf-8"))
    except KeyboardInterrupt as error:
        run_id = getattr(error, "run_id", None) or state["run_id"]
        resume_command = project_command('evaluate', project_path.name, project_path.parent)
        if run_id:
            import shlex
            import subprocess
            resume_options = ["--resume", str(run_id)]
            for flag, value in (("--model", getattr(args, "model", None)), ("--provider", getattr(args, "provider", None)),
                                ("--base-url", getattr(args, "base_url", None)), ("--api-key-env", getattr(args, "api_key_env", None))):
                if value is not None:
                    resume_options.extend([flag, str(value)])
            if getattr(args, "allow_unreviewed", False):
                resume_options.append("--allow-unreviewed")
            if getattr(args, "vault", False):
                resume_options.append("--vault")
            for kind, destination in exports.items():
                resume_options.append(f"--{kind}")
                if destination is not None:
                    resume_options.append(str(destination))
            resume_command += " " + (subprocess.list2cmdline(resume_options) if os.name == "nt" else shlex.join(resume_options))
        payload = {"status": "interrupted", "run_id": run_id, "resume_command": resume_command if run_id else None}
        if quiet:
            print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        else:
            if run_id:
                print("Evaluation interrupted. Completed responses are saved.", file=sys.stderr)
                print(f"Resume with matching model settings: {resume_command}", file=sys.stderr)
            else:
                print("Evaluation interrupted before a saved run was created.", file=sys.stderr)
        return 130
    except ImportError:
        extra = "openai" if provider in ("openai", "openai-compatible") else "providers"
        print(f"Install chameleon-eval[{extra}] to use the selected provider.", file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, NotImplementedError, ValidationError) as error:
        print(f"Could not run direct evaluation. {error}", file=sys.stderr)
        return 1
    directory = paths["score"].parent
    try:
        saved = export_reports(project, directory, exports)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        retry = project_command("report", project_path.name, project_path.parent)
        print(f"Evaluation saved in {directory}. Report export failed. {error}\n"
              f"Retry without running the model again with {retry} --run {directory.name} and the export flags.",
              file=sys.stderr)
        return 1
    print(render_report(directory, json_output=quiet, failure_limit=getattr(args, "failures", 10), exports=saved))
    return 0 if summary.get("chameleon_score") is not None else 1


def cmd_evaluate(args):
    """Evaluate target model on distorted questions."""
    import yaml
    from dotenv import load_dotenv, set_key
    
    if not getattr(args, "json", False):
        print_banner()
    
    project_name = args.project
    projects_dir = Path(args.projects_dir)
    project_path = projects_dir / project_name
    
    if not project_path.exists():
        print(f"Project '{project_name}' not found", file=sys.stderr)
        return 1
    
    # Load project config to get target model vendor
    config_path = project_path / "config.yaml"
    env_path = project_path / ".env"
    
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f) or {}
        if not isinstance(config, dict) or not isinstance(config.get("target_model", {}), dict):
            raise ValueError("The target_model section must be a YAML mapping.")
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Check {config_path}. {error}", file=sys.stderr)
        return 1

    target = config.get("target_model", {})
    base_url = getattr(args, "base_url", None)
    provider_override = getattr(args, "provider", None)
    mode = getattr(args, "mode", None) or (
        "direct" if base_url is not None or provider_override is not None else target.get("mode", "batch")
    )
    if mode == "direct":
        return _cmd_evaluate_direct(args, project_path, target)
    if getattr(args, "markdown", None) or getattr(args, "pdf", None):
        print("--markdown and --pdf require direct evaluation. Use --mode direct.", file=sys.stderr)
        return 1
    if getattr(args, "resume", None) or getattr(args, "json", False) or getattr(args, "estimate_file", None) or getattr(args, "vault", False):
        print("--resume, --estimate-file, --vault and --json require direct evaluation. Use --mode direct.", file=sys.stderr)
        return 1
    if mode != "batch":
        print(f"Set target_model.mode to direct or batch in {config_path}.", file=sys.stderr)
        return 1
    if config.get("project", {}).get("modality", "text") != "text":
        print("Media modalities require --mode direct. The legacy Batch path supports text only.", file=sys.stderr)
        return 1
    try:
        from chameleon.core.datasets import load_project_questions
        from chameleon.cli.onboarding import _validate_batch_answers
        _validate_batch_answers(load_project_questions(Project.load(project_path)))
    except (OSError, ValueError, TypeError) as exc:
        print(f"Could not run Batch evaluation. {exc}", file=sys.stderr)
        return 1
    if base_url is not None or getattr(args, "api_key_env", None) or getattr(args, "model", None):
        print("Use --mode direct with --base-url, --api-key-env, or --model.", file=sys.stderr)
        return 1
    if (provider_override or target.get("provider") or target.get("vendor", "openai")) != "openai":
        print("OpenAI Batch requires --provider openai. Select --mode direct for other providers.", file=sys.stderr)
        return 1
    if not any((project_path / "distorted_data" / filename).is_file() for filename in (
        "distortions_complete.csv", "distortions_in_progress.csv"
    )):
        print("Generate distortions before evaluating the model.", file=sys.stderr)
        print(f"   {project_command('distort', project_name, projects_dir)}", file=sys.stderr)
        return 1

    target_vendor = target.get("vendor", "openai").upper()
    target_model = target.get("name", "gpt-4o")
    api_key_name = f"{target_vendor}_API_KEY"
    
    def get_and_validate_key(env_path, api_key_name, target_vendor, target_model):
        """Get API key and validate it works."""
        import os
        load_dotenv(env_path, override=True)
        api_key = os.getenv(api_key_name)
        
        if not api_key:
            print(f"⚠️  {api_key_name} not found in project .env file")
            print(f"   Target model: {target_vendor.lower()} / {target_model}")
            print()
            return None, False
        
        # Validate the key by making a test request
        if target_vendor == "OPENAI":
            try:
                import openai
                client = openai.OpenAI(api_key=api_key)
                # Quick validation - list models (minimal API call)
                client.models.list()
                return api_key, True
            except Exception as e:
                error_msg = str(e)
                if "401" in error_msg or "invalid_api_key" in error_msg:
                    print(f"❌ Invalid {api_key_name} in .env file")
                    print(f"   Error: API key is incorrect or expired")
                    return api_key, False
                elif "429" in error_msg:
                    # Rate limited but key is valid
                    return api_key, True
                else:
                    print(f"⚠️  Could not validate API key: {e}")
                    return api_key, True  # Assume valid, let it fail later if not
        
        return api_key, True  # Non-OpenAI vendors, assume valid
    
    import os
    api_key, is_valid = get_and_validate_key(env_path, api_key_name, target_vendor, target_model)
    
    # If no key or invalid key, prompt for new one
    while not api_key or not is_valid:
        print()
        new_key = input(f"Enter your {target_vendor} API key (or 'q' to cancel): ").strip()
        
        if new_key.lower() == 'q':
            print("❌ Evaluation cancelled.")
            return 1
        
        if not new_key:
            print("❌ No API key provided.")
            continue
        
        # Save to .env file
        if not env_path.exists():
            env_path.touch()
        
        set_key(str(env_path), api_key_name, new_key)
        os.environ[api_key_name] = new_key
        print(f"✅ {api_key_name} saved to {env_path}")
        
        # Validate the new key
        api_key, is_valid = get_and_validate_key(env_path, api_key_name, target_vendor, target_model)
        
        if is_valid:
            print("✅ API key validated successfully!")
            break
    
    print()
    print(f"🎯 Running evaluation for project: {project_name}")
    print(f"   Target model: {target_vendor.lower()} / {target_model}")
    print()
    
    try:
        from chameleon.evaluation import run_evaluation
        
        result = run_evaluation(project_name, str(projects_dir))
        
        return 0 if result.get("status") == "complete" else 1
        
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("   Install with: pip install openai")
        return 1
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1


def cmd_delete(args):
    """Delete a project with double confirmation."""
    import shutil
    
    print_banner()
    
    project_name = args.project
    projects_dir = Path(args.projects_dir)
    project_path = projects_dir / project_name
    
    if not project_path.exists():
        print(f"❌ Project '{project_name}' not found")
        return 1
    
    # Show project info
    print(f"🗑️  DELETE PROJECT: {project_name}")
    print(f"   Location: {project_path}")
    print()
    
    # Count files
    file_count = sum(1 for _ in project_path.rglob("*") if _.is_file())
    print(f"   ⚠️  This will permanently delete {file_count} files!")
    print()
    
    if not args.force:
        # First confirmation
        confirm1 = input(f"   Are you sure you want to delete '{project_name}'? (yes/no): ").strip().lower()
        
        if confirm1 != 'yes':
            print("   ❌ Deletion cancelled.")
            return 0
        
        # Second confirmation - type project name
        print()
        confirm2 = input(f"   Type the project name to confirm: ").strip()
        
        if confirm2 != project_name:
            print(f"   ❌ Names don't match. Deletion cancelled.")
            return 0
    
    # Delete the project
    try:
        shutil.rmtree(project_path)
        print(f"\n   ✅ Project '{project_name}' deleted successfully.")
        return 0
    except Exception as e:
        print(f"\n   ❌ Error deleting project: {e}")
        return 1


def cmd_edit(args):
    """Edit direct projects through the shared settings validator."""
    from chameleon.kernel import BenchmarkKernel
    from chameleon.cli.parity import parse_parameters
    from chameleon.core.design import mu_generation_config
    try:
        kernel = BenchmarkKernel(args.projects_dir)
        project = kernel.load_project(args.project)
        if project.get_user_config().get("target_model", {}).get("mode") == "batch":
            return _cmd_edit_legacy(args)
        settings = kernel.get_settings(project)
        print(f"Experiment settings: {project.config.project_name}")
        print(json.dumps(settings, indent=2, ensure_ascii=False))
        names = ("levels", "variants", "axis", "transform", "seed", "parameters", "generator", "target", "transport", "scoring")
        selected = input("Field to edit (" + ", ".join(names) + "; q to cancel): ").strip()
        if selected.lower() in {"q", "quit", "exit", ""}:
            return 0
        if selected not in names:
            raise ValueError("Choose one of the displayed setting names.")
        value = input("New value (JSON object for parameters/connections/transport): ").strip()
        specification = value
        if selected == "levels":
            value = validate_miu_values(value, seed=settings.get("mu_generation", {}).get("seed", 42))
        elif selected in {"variants", "seed"}:
            value = int(value)
        elif selected in {"parameters", "generator", "target", "transport", "scoring"}:
            value = parse_parameters(value)
        reset = False
        if selected in {"levels", "variants", "axis", "transform", "seed", "parameters"} and any(p.name != ".gitkeep" for p in project.distorted_data_dir.iterdir()):
            reset = get_yes_no("Changing the distortion design archives current variants and requires a new review. Continue?", default=False)
            if not reset:
                return 0
        elif not get_yes_no("Apply this setting?", default=True):
            return 0
        updates = {selected: value}
        if selected == "levels":
            updates["mu_generation"] = mu_generation_config(specification, seed=settings.get("mu_generation", {}).get("seed", 42))
        project = kernel.configure(project, **updates, reset_variants=reset)
        print(json.dumps(kernel.get_settings(project), indent=2, ensure_ascii=False))
        print("Settings saved. Existing benchmark reports remain available.")
        return 0
    except (EOFError, KeyboardInterrupt):
        print("\nEdit cancelled.")
        return 0
    except (OSError, ValueError, TypeError, NotImplementedError, ValidationError) as exc:
        print(f"Could not update settings. {exc}", file=sys.stderr)
        return 1


def _cmd_edit_legacy(args):
    """Edit project configuration interactively."""
    import yaml
    
    print_banner()
    
    project_name = args.project
    projects_dir = Path(args.projects_dir)
    project_path = projects_dir / project_name
    config_path = project_path / "config.yaml"
    
    if not project_path.exists():
        print(f"❌ Project '{project_name}' not found")
        return 1
    
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        return 1
    
    # Load current config
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"✏️  EDIT PROJECT: {project_name}")
    print("=" * 50)
    print("\nCurrent configuration:")
    print("-" * 30)
    
    # Show current settings
    target_model = config.get("target_model", {})
    distortion = config.get("distortion", {})
    
    print(f"   Target Vendor: {target_model.get('vendor', 'N/A')}")
    print(f"   Target Model: {target_model.get('name', 'N/A')}")
    print(f"   Miu Values: {distortion.get('miu_values', 'N/A')}")
    print(f"   Distortions/Question: {distortion.get('distortions_per_question', 'N/A')}")
    print(f"   Distortion Engine: {distortion.get('engine_type', 'N/A')}")
    print(f"   Distortion Model: {distortion.get('model', 'N/A')}")
    print()
    
    changes_made = False
    
    # Edit options
    print("What would you like to edit?")
    print("   1. Target model (vendor/name)")
    print("   2. Miu values")
    print("   3. Distortions per question")
    print("   4. Distortion engine settings")
    print("   5. All settings (go through everything)")
    print("   q. Cancel")
    print()
    
    choice = input("Enter choice (1-5 or q): ").strip().lower()
    
    if choice == 'q':
        print("   ❌ Edit cancelled.")
        return 0
    
    if choice in ['1', '5']:
        print("\n--- Target Model ---")
        vendors = ["openai", "anthropic", "mistral"]
        current_vendor = target_model.get('vendor', 'openai')
        print(f"   Current vendor: {current_vendor}")
        new_vendor = input(f"   New vendor ({'/'.join(vendors)}) [Enter to keep]: ").strip().lower()
        if new_vendor and new_vendor in vendors:
            config['target_model']['vendor'] = new_vendor
            changes_made = True
        
        current_model = target_model.get('name', '')
        print(f"   Current model: {current_model}")
        new_model = input(f"   New model name [Enter to keep]: ").strip()
        if new_model:
            config['target_model']['name'] = new_model
            changes_made = True
    
    if choice in ['2', '5']:
        print("\n--- Miu Values ---")
        current_miu = distortion.get('miu_values', [])
        print(f"   Current: {current_miu}")
        print("   Enter new values as comma-separated (e.g., 0.0,0.1,0.5,0.9)")
        print("   Or range (e.g., 0.0-0.9:0.1)")
        new_miu = input("   New miu values [Enter to keep]: ").strip()
        if new_miu:
            try:
                config['distortion']['miu_values'] = validate_miu_values(new_miu)
                changes_made = True
            except ValidationError as exc:
                print(f"Invalid μ settings: {exc}. Keeping current values.")

    if choice in ['3', '5']:
        print("\n--- Distortions per Question ---")
        current_dpq = distortion.get('distortions_per_question', 10)
        print(f"   Current: {current_dpq}")
        new_dpq = input("   New value [Enter to keep]: ").strip()
        if new_dpq:
            try:
                config['distortion']['distortions_per_question'] = int(new_dpq)
                changes_made = True
            except:
                print("   ⚠️ Invalid number, keeping current value")
    
    if choice in ['4', '5']:
        print("\n--- Distortion Engine ---")
        current_engine = distortion.get('engine_type', 'api')
        print(f"   Current engine: {current_engine}")
        new_engine = input("   New engine (api/local) [Enter to keep]: ").strip().lower()
        if new_engine in ['api', 'local']:
            config['distortion']['engine_type'] = new_engine
            changes_made = True
        
        current_dm = distortion.get('model', '')
        print(f"   Current distortion model: {current_dm}")
        new_dm = input("   New model [Enter to keep]: ").strip()
        if new_dm:
            config['distortion']['model'] = new_dm
            changes_made = True
    
    if not changes_made:
        print("\n   ℹ️ No changes made.")
        return 0
    
    # Save config
    print("\n--- Summary of Changes ---")
    print(f"   Target Model: {config['target_model'].get('vendor')}/{config['target_model'].get('name')}")
    print(f"   Miu Values: {config['distortion'].get('miu_values')}")
    print(f"   Distortions/Question: {config['distortion'].get('distortions_per_question')}")
    print()
    
    save = input("Save changes? (y/n): ").strip().lower()
    if save != 'y':
        print("   ❌ Changes discarded.")
        return 0
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    print(f"   ✅ Configuration saved to {config_path}")
    
    # Ask if they want to regenerate distortions
    print()
    regen = input("   Do you want to regenerate distortions with new settings? (y/n): ").strip().lower()
    if regen == 'y':
        print("\n   🔄 Starting distortion regeneration...")
        # Create args-like object for cmd_distort
        class DistortArgs:
            project = project_name
            projects_dir = str(projects_dir)
            yes = False
        
        return cmd_distort(DistortArgs())
    
    return 0


def cmd_workflow(args):
    """Run direct stages through the shared kernel; never bypass human review."""
    from chameleon.kernel import BenchmarkKernel
    try:
        kernel = BenchmarkKernel(args.projects_dir)
        project = kernel.load_project(args.project)
        target = project.get_user_config().get("target_model", {})
        if target.get("mode", "direct") == "batch":
            if getattr(args, "vault", False):
                raise ValueError("--vault requires the direct workflow. Set evaluation mode to direct before using saved credentials.")
            if getattr(project.config.modality, "value", project.config.modality) != "text":
                raise ValueError("The legacy Batch workflow supports text only.")
            from chameleon.core.datasets import load_project_questions
            from chameleon.cli.onboarding import _validate_batch_answers
            _validate_batch_answers(load_project_questions(project))
            from chameleon.workflow import run_workflow
            result = run_workflow(args.project, args.projects_dir,
                skip_distortion=args.skip_distortion, skip_evaluation=args.skip_evaluation,
                skip_analysis=args.skip_analysis)
            return 0 if result.get("status") == "success" else 1
        if not any((args.skip_distortion, args.skip_evaluation, args.skip_analysis, args.allow_unreviewed)):
            from chameleon.cli.journeys import cmd_launch
            prepared = argparse.Namespace(**vars(args))
            prepared.yes, prepared.json = True, False
            return cmd_launch(prepared)
        if not args.skip_distortion:
            result = _run_project_distortions(args, project.project_dir)
            if result.get("status") != "complete" or result.get("incomplete", 0):
                raise ValueError("Distortion generation is incomplete. Rerun distort after inspecting its output.")
        if not args.skip_evaluation:
            return _cmd_evaluate_direct(args, project.project_dir, target)
        if not args.skip_analysis:
            from chameleon.cli.parity import cmd_report
            report_args = argparse.Namespace(**vars(args))
            report_args.run, report_args.json, report_args.failures = None, False, 10
            return cmd_report(report_args)
        return 0
    except (ValueError, TypeError, OSError, ImportError, NotImplementedError, ValidationError) as exc:
        print(f"Could not complete workflow. {exc}", file=sys.stderr)
        return 1


def cmd_config(args):
    """Show exact project settings or legacy global defaults."""
    if getattr(args, "project", None):
        from chameleon.kernel import BenchmarkKernel
        try:
            kernel = BenchmarkKernel(args.projects_dir)
            settings = kernel.get_settings(kernel.load_project(args.project))
            print(json.dumps(settings, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        except (OSError, ValueError, TypeError, NotImplementedError) as exc:
            print(f"Could not read project settings. {exc}", file=sys.stderr)
            return 1
    print_banner()
    
    config = ChameleonConfig.load()
    
    if args.show:
        print("Legacy global defaults. Use settings --project NAME for the actual experiment settings.\n")
        
        for key, value in config.to_dict().items():
            print(f"   {key}: {value}")
        
        print("\n📋 Validation:")
        validation = config.validate()
        for key, value in validation.items():
            status = "✅" if value else "❌"
            print(f"   {status} {key}")
        
        return 0
    
    # Save config
    config.save()
    print("✅ Configuration saved")
    return 0


def cmd_help(args):
    """Show help information."""
    args.parser.print_help()
    return 0


def main(argv: Optional[List[str]] = None):
    """Main CLI entry point."""
    from chameleon.models.providers import PROVIDER_SPECS, provider_name

    providers = [name for name in PROVIDER_SPECS if name != "python"]
    generator_providers = list(dict.fromkeys(["mistral", *providers]))

    def distortion_provider_id(value):
        return "mistral" if value.strip().lower() == "mistral" else provider_name(value)

    parser = argparse.ArgumentParser(
        prog="chameleon",
        description="Benchmark model robustness across text, images, audio, video, time series and recorded sensor data.",
        epilog=(
            "Start with `chameleon init --help`, then inspect `chameleon settings -p NAME`.\n"
            "UI and CLI share the same experiments, variants, review decisions, and reports."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    projects_dir_help = f"Base directory for projects (default: {DEFAULT_PROJECTS_DIR})"
    parser.add_argument(
        "--projects-dir",
        default=DEFAULT_PROJECTS_DIR,
        help=projects_dir_help,
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    def add_command(name, help_text):
        command = subparsers.add_parser(name, help=help_text, description=help_text)
        # An omitted subcommand option must preserve any value before the command.
        command.add_argument("--projects-dir", default=argparse.SUPPRESS, help=projects_dir_help)
        return command

    def add_report_exports(command):
        command.add_argument("--markdown", nargs="?", const=True, type=Path, metavar="FILE",
                             help="Show the saved Markdown path or copy the standalone report to a new .md file")
        command.add_argument("--pdf", nargs="?", const=True, type=Path, metavar="FILE",
                             help="Export a PDF to final_report/REPORT.pdf or a new .pdf file (requires the pdf extra)")

    demo_parser = add_command("demo", "Run a synthetic benchmark offline")
    demo_parser.add_argument("--name", "-n", "--project", "-p", default="demo", help="New project name (default: demo)")
    demo_parser.set_defaults(func=cmd_demo)

    ui_parser = add_command("ui", "Open the local dashboard to set up, review and run benchmarks")
    ui_parser.add_argument("--port", type=int, default=8501, help="Local server port (default: 8501)")
    ui_parser.set_defaults(func=cmd_ui)

    init_parser = add_command("init", "Create a project interactively or from local data")
    init_parser.add_argument("--name", "-n", help="Project name")
    init_parser.add_argument("--modality", "-m", choices=CLI_MODALITIES, help="Input type for this project")
    init_parser.add_argument("--model", help="Exact model ID. The media preset selects the model for the chosen modality.")
    init_parser.add_argument("--provider", choices=providers, type=provider_name, help="Target provider for direct evaluation (default: openai, grok aliases xai)")
    init_parser.add_argument("--evaluation-mode", choices=("direct", "batch"), help="Evaluation mode for --yes (default: direct)")
    from chameleon.preflight import LOCAL_SERVER_PRESETS
    generator_presets = [key for key in LOCAL_SERVER_PRESETS if key != "media"]
    init_parser.add_argument("--local-server", choices=list(LOCAL_SERVER_PRESETS),
                             help="Use a running compatible server. The media preset selects a local image, audio or video multiple-choice model and defaults to asset-only transformations.")
    init_parser.add_argument("--generator-local-server", choices=generator_presets)
    init_parser.add_argument("--base-url", help="OpenAI-compatible API URL for direct evaluation with --yes")
    init_parser.add_argument("--api-key-env", metavar="ENV_NAME", help="Save the name of the target key variable for direct evaluation")
    init_parser.add_argument("--backend", "-b", choices=[b.value for b in BackendType], help="Backend type")
    init_parser.add_argument("--description", "-d", help="Project description")
    init_parser.add_argument("--mu", "--miu", dest="miu", help="μ list, range (0-1:0.1), or random:COUNT; default ten nonzero levels plus baseline")
    init_parser.add_argument("--mu-seed", type=int, default=42, help="Seed for random μ sampling; the realized grid is saved (default: 42)")
    init_parser.add_argument("--distortions-per-question", "--variants", "--n", "-N", type=int, help="N variants per question per nonzero μ. Defaults to 1 with --local-server media and 10 otherwise.")
    init_parser.add_argument("--aggregation", choices=("trial_median", "mean", "question_median"), help="How to aggregate repeated variants (default: trial_median)")
    init_parser.add_argument("--mu-weighting", choices=("uniform", "severity"), help="How μ levels contribute to the score (default: uniform)")
    init_parser.add_argument("--answer-format", choices=("choice", "strict"), help="Accept an unambiguous choice or require an exact label (default: choice)")
    init_parser.add_argument(
        "--preset", choices=("quick", "full"),
        help="Full uses ten nonzero μ levels and N=10. Quick uses three and N=1. The media server defaults to ten levels and N=1.",
    )
    init_parser.add_argument(
        "--data", action="append", type=Path, metavar="FILE",
        help="Import a local questions file with --yes (repeat for multiple files)",
    )
    init_parser.add_argument(
        "--yes", "-y", action="store_true",
        help="Create the project offline without prompts. Supply --name, --data and either --model or --local-server media.",
    )
    init_parser.add_argument("--axis", choices=("question", "media", "joint"), help="What to distort; joint applies the same μ to question and media")
    init_parser.add_argument("--transform", help="Modality transform name (see modules and settings)")
    init_parser.add_argument("--parameters", help="Transform parameters as a JSON object")
    init_parser.add_argument("--seed", type=int, help="Reproducible media transform seed")
    init_parser.add_argument("--generator-provider", choices=generator_providers, type=distortion_provider_id, help="Defaults to target provider")
    init_parser.add_argument("--generator-model", help="Defaults to target model")
    init_parser.add_argument("--generator-base-url", help="Compatible generator endpoint")
    init_parser.add_argument("--generator-api-key-env", help="Generator credential variable name")
    init_parser.set_defaults(func=cmd_init)

    validate_parser = add_command("validate", "Check original questions offline")
    validate_source = validate_parser.add_mutually_exclusive_group(required=True)
    validate_source.add_argument("--data", action="append", type=Path, metavar="FILE", help="Questions file (repeatable)")
    validate_source.add_argument("--project", "-p", help="Validate a project's original_data CSV files")
    validate_parser.add_argument("--modality", choices=CLI_MODALITIES, default="text", help="Input type for --data. With --project, use its saved settings.")
    validate_parser.add_argument("--time-column", help="First time/index column for numeric --data assets (default: time)")
    validate_parser.set_defaults(func=cmd_validate)

    doctor_parser = add_command("doctor", "Check local setup and which live-run credentials are available")
    doctor_parser.add_argument("--project", "-p", help="Also check a project's config and original data")
    doctor_parser.set_defaults(func=cmd_doctor)

    from chameleon.cli.credentials import cmd_keys
    keys_parser = add_command("keys", "Manage encrypted provider credentials; secrets are entered through hidden prompts")
    keys_parser.add_argument("action", choices=("status", "list", "set", "delete"))
    keys_parser.add_argument("--provider", choices=providers, type=provider_name, help="Exact provider destination for set/delete")
    keys_parser.add_argument("--base-url", help="Exact custom endpoint for an openai-compatible credential")
    keys_parser.add_argument("--json", action="store_true", help="Metadata only; never prints credentials or passphrases")
    keys_parser.set_defaults(func=cmd_keys)

    # list command
    list_parser = add_command("list", "List all projects")
    list_parser.set_defaults(func=cmd_list)
    
    # status command
    status_parser = add_command("status", "Show project status")
    status_parser.add_argument("--project", "-p", required=True, help="Project name")
    status_parser.add_argument("--json", action="store_true", help="Machine-readable settings and progress")
    status_parser.set_defaults(func=cmd_status)
    
    # analyze command
    analyze_parser = add_command("analyze", "Analyze results and generate a report")
    analyze_parser.add_argument("--project", "-p", required=True, help="Project name")
    analyze_parser.set_defaults(func=cmd_analyze)
    
    # distort command
    distort_parser = add_command("distort", "Rewrite questions, transform assets locally, or do both")
    distort_parser.add_argument("--project", "-p", required=True, help="Project name")
    distort_parser.add_argument("--yes", "-y", action="store_true", help="Skip confirmation")
    distort_parser.add_argument("--provider", choices=generator_providers, type=distortion_provider_id, help="Paraphrase provider (defaults to project settings)")
    distort_parser.add_argument("--model", help="Paraphrase model ID")
    distort_parser.add_argument("--base-url", help="API base URL for an OpenAI-compatible paraphrase model")
    distort_parser.add_argument("--api-key-env", metavar="ENV_NAME", help="Credential environment variable for the paraphrase provider")
    distort_parser.add_argument("--json", action="store_true", help="Machine-readable result; requires --yes and suppresses terminal progress")
    distort_parser.add_argument("--vault", action="store_true", help="Unlock the encrypted vault for this exact provider/endpoint when no explicit environment key is set")
    distort_parser.set_defaults(func=cmd_distort)
    
    # evaluate command
    evaluate_parser = add_command("evaluate", "Evaluate a model through a hosted provider or local endpoint")
    evaluate_parser.add_argument("--project", "-p", required=True, help="Project name")
    evaluate_parser.add_argument("--mode", choices=("batch", "direct"), help="Evaluation mode (defaults to project settings)")
    evaluate_parser.add_argument("--model", help="Override the target model in direct mode")
    evaluate_parser.add_argument("--provider", choices=providers, type=provider_name, help="Select a provider in direct mode (grok aliases xai)")
    evaluate_parser.add_argument("--base-url", help="OpenAI-compatible API URL for direct mode")
    evaluate_parser.add_argument("--api-key-env", metavar="ENV_NAME", help="Key variable for direct mode (explicit for custom endpoints)")
    evaluate_parser.add_argument("--allow-unreviewed", action="store_true", help="Explicit exploratory evaluation; results remain provisional")
    evaluate_parser.add_argument("--failures", type=int, default=10, help="Number of failure pairs to print in the terminal")
    evaluate_parser.add_argument("--resume", metavar="RUN_ID", help="Resume a saved direct run; input, model connection, and scoring must match")
    evaluate_parser.add_argument("--estimate-file", type=Path, help="Use a matching quote saved from estimate --json; otherwise read cached prices without refreshing")
    evaluate_parser.add_argument("--json", action="store_true", help="Machine-readable report without terminal progress")
    evaluate_parser.add_argument("--vault", action="store_true", help="Unlock the encrypted vault for this exact provider/endpoint in direct mode")
    add_report_exports(evaluate_parser)
    evaluate_parser.set_defaults(func=cmd_evaluate)
    
    # workflow command
    workflow_parser = add_command("workflow", "Run the complete workflow")
    workflow_parser.add_argument("--project", "-p", required=True, help="Project name")
    workflow_parser.add_argument("--skip-distortion", action="store_true", help="Skip distortion stage")
    workflow_parser.add_argument("--skip-evaluation", action="store_true", help="Skip evaluation stage")
    workflow_parser.add_argument("--skip-analysis", action="store_true", help="Skip analysis stage")
    workflow_parser.add_argument("--allow-unreviewed", action="store_true", help="Explicit exploratory evaluation after generation; otherwise review is required")
    workflow_parser.add_argument("--vault", action="store_true", help="Use saved encrypted credentials for each exact direct provider destination")
    workflow_parser.set_defaults(func=cmd_workflow)
    
    from chameleon.cli.parity import cmd_settings, cmd_review, cmd_report, cmd_verify, cmd_connect, cmd_modules, cmd_runs, cmd_estimate
    runs_parser = add_command("runs", "Inspect durable generation/evaluation progress and saved event logs")
    runs_parser.add_argument("--project", "-p", required=True)
    runs_parser.add_argument("--run", metavar="RUN_ID", help="Show one saved run; omit to list runs")
    runs_parser.add_argument("--logs", action="store_true", help="Include redacted saved events; requires --run")
    runs_parser.add_argument("--limit", type=int, default=1000, help="Maximum number of recent log events to return (default: 1000)")
    runs_parser.add_argument("--json", action="store_true")
    runs_parser.set_defaults(func=cmd_runs)

    estimate_parser = add_command("estimate", "Estimate target and generator costs with explicit assumptions and pricing provenance")
    estimate_parser.add_argument("--project", "-p", required=True)
    estimate_parser.add_argument("--refresh-prices", action="store_true", help="Explicitly fetch current public pricing; otherwise use cached prices without network access")
    for prefix, role in (("", "target"), ("generator-", "generator")):
        estimate_parser.add_argument(f"--{prefix}input-tokens", type=int, help=f"Assumed input tokens per {role} request")
        estimate_parser.add_argument(f"--{prefix}output-tokens", type=int, help=f"Assumed output tokens per {role} request")
        estimate_parser.add_argument(f"--{prefix}input-rate", type=float, help=f"Manual {role} input price in USD per million tokens; supply output rate too")
        estimate_parser.add_argument(f"--{prefix}output-rate", type=float, help=f"Manual {role} output price in USD per million tokens; supply input rate too")
    estimate_parser.add_argument("--json", action="store_true")
    estimate_parser.set_defaults(func=cmd_estimate)
    from chameleon.cli.journeys import cmd_questions, cmd_plan, cmd_launch, cmd_continue, cmd_pause, cmd_operations
    questions_parser = add_command("questions", "Author a canonical question document or export immutable project questions")
    source = questions_parser.add_mutually_exclusive_group()
    source.add_argument("--project", "-p")
    source.add_argument("--file", type=Path, help="Read an input document; --add appends and saves to this file")
    questions_parser.add_argument("--add", action="store_true", help="Add one question from flags or interactive prompts")
    questions_parser.add_argument("--add-file", action="append", type=Path, help="Merge an input questions file; repeatable")
    questions_parser.add_argument("--export", type=Path, help="Save a canonical JSON input document")
    questions_parser.add_argument("--question")
    questions_parser.add_argument("--question-type", choices=("multiple_choice", "reference_answer"))
    questions_parser.add_argument("--options", help='JSON choices for multiple choice, e.g. {"A":"Yes","B":"No"}')
    questions_parser.add_argument("--answer", help="Correct choice label or exact literal reference answer")
    questions_parser.add_argument("--question-id")
    questions_parser.add_argument("--subject")
    questions_parser.add_argument("--asset-path", type=Path)
    questions_parser.add_argument("--invariants", help="What the media transform must preserve for the answer to stay correct")
    questions_parser.add_argument("--json", action="store_true", help="Write the structured document to stdout without prompts")
    questions_parser.set_defaults(func=cmd_questions)

    plan_parser = add_command("plan", "Preview final settings, questions, request counts, tokens and costs without model calls")
    plan_parser.add_argument("--project", "-p", required=True)
    preview = plan_parser.add_mutually_exclusive_group()
    preview.add_argument("--questions", type=int, default=5, help="Number of preview questions (default: 5)")
    preview.add_argument("--all-questions", action="store_true")
    plan_parser.add_argument("--refresh-prices", action="store_true", help="Explicitly fetch public prices; never calls a model")
    for prefix, role in (("", "target"), ("generator-", "generator")):
        for name in ("input-tokens", "output-tokens"):
            plan_parser.add_argument(f"--{prefix}{name}", type=int, help=f"Assumed tokens per {role} request")
        for name in ("input-rate", "output-rate"):
            plan_parser.add_argument(f"--{prefix}{name}", type=float, help=f"Manual {role} USD price per million tokens; provide both rates")
    plan_parser.add_argument("--json", action="store_true")
    plan_parser.set_defaults(func=cmd_plan)

    for name, action, description in (("launch", cmd_launch, "Check actual connections, generate variants, and stop for semantic review"),
                                      ("continue", cmd_continue, "Continue saved work or evaluate after explicit semantic approval")):
        operation_parser = add_command(name, description)
        operation_parser.add_argument("--project", "-p", required=True)
        if name == "continue":
            operation_parser.add_argument("--operation", help="Saved operation ID; defaults to latest")
        else:
            operation_parser.add_argument("--estimate-file", type=Path, help="Accept a matching saved plan or estimate JSON, preserving its rates and token assumptions")
        operation_parser.add_argument("--yes", "-y", action="store_true", help="Accept the displayed plan and small diagnostic requests; hosted charges may apply")
        operation_parser.add_argument("--json", action="store_true", help="Machine-readable final state; requires --yes")
        operation_parser.add_argument("--vault", action="store_true", help="Unlock credentials scoped to each exact provider destination")
        operation_parser.set_defaults(func=action)
    pause_parser = add_command("pause", "Request a cooperative pause at the next saved request boundary")
    pause_parser.add_argument("--project", "-p", required=True)
    pause_parser.add_argument("--operation", help="Operation ID; defaults to latest")
    pause_parser.add_argument("--json", action="store_true")
    pause_parser.set_defaults(func=cmd_pause)
    operations_parser = add_command("operations", "Inspect durable pipeline state and redacted event logs")
    operations_parser.add_argument("--project", "-p", required=True)
    operations_parser.add_argument("--operation", help="Operation ID; omit to list all")
    operations_parser.add_argument("--logs", action="store_true", help="Include saved events; requires --operation")
    operations_parser.add_argument("--limit", type=int, default=100)
    operations_parser.add_argument("--json", action="store_true")
    operations_parser.set_defaults(func=cmd_operations)
    modules_parser = add_command("modules", "List executable modality modules")
    modules_parser.add_argument("--json", action="store_true", help="Machine-readable output")
    modules_parser.set_defaults(func=cmd_modules)

    settings_parser = add_command("settings", "Show or update the exact shared experiment settings")
    settings_parser.add_argument("--project", "-p", required=True)
    settings_parser.add_argument("--mu", "--miu", dest="miu", help="μ list, range, or random:COUNT; baseline μ=0 is always included")
    settings_parser.add_argument("--mu-seed", type=int, default=42, help="Seed used with --mu random:COUNT; does not resample an existing grid on its own")
    settings_parser.add_argument("--distortions-per-question", "--variants", "--n", "-N", type=int, help="N variants per question per nonzero μ; positive integer")
    settings_parser.add_argument("--aggregation", choices=("trial_median", "mean", "question_median"))
    settings_parser.add_argument("--mu-weighting", choices=("uniform", "severity"))
    settings_parser.add_argument("--answer-format", choices=("choice", "strict"))
    settings_parser.add_argument("--axis", choices=("question", "media", "joint"))
    settings_parser.add_argument("--transform")
    settings_parser.add_argument("--parameters", help="Transform parameters as a JSON object")
    settings_parser.add_argument("--transport", help="Media transport limits/settings as a JSON object, including max_asset_bytes, max_table_chars, video_fps, units")
    settings_parser.add_argument("--seed", type=int)
    settings_parser.add_argument("--reset-variants", action="store_true", help="Archive current variants when changing the distortion design; saved reports remain")
    for role in ("generator", "target"):
        settings_parser.add_argument(f"--{role}-provider", choices=(generator_providers if role == "generator" else providers), type=(distortion_provider_id if role == "generator" else provider_name))
        settings_parser.add_argument(f"--{role}-model")
        settings_parser.add_argument(f"--{role}-local-server", choices=generator_presets if role == "generator" else list(LOCAL_SERVER_PRESETS))
        settings_parser.add_argument(f"--{role}-base-url")
        settings_parser.add_argument(f"--{role}-api-key-env", help="Environment variable name, never a secret value")
    settings_parser.add_argument("--json", action="store_true")
    settings_parser.set_defaults(func=cmd_settings)

    review_parser = add_command("review", "Inspect, export, edit, and approve variants with shared review checks")
    review_parser.add_argument("--project", "-p", required=True)
    review_parser.add_argument("--export", type=Path, help="Export review CSV")
    review_parser.add_argument("--import", dest="import_file", type=Path, help="Import edited review CSV; changed content loses approval")
    review_decision = review_parser.add_mutually_exclusive_group()
    review_decision.add_argument("--approve", action="store_true")
    review_decision.add_argument("--reject", action="store_true")
    review_parser.add_argument("--question-id", action="append", help="Select all variants of a question; repeatable")
    review_parser.add_argument("--distortion-id", action="append", help="Select an individual variant; repeatable")
    review_parser.add_argument("--all", action="store_true", help="Explicitly select every variant")
    review_parser.add_argument("--reviewer", help="Name or identifier of the human reviewer")
    review_parser.add_argument("--reason", help="Why the transformation preserves the task, or why it does not")
    review_parser.add_argument("--json", action="store_true")
    review_parser.set_defaults(func=cmd_review)

    report_parser = add_command("report", "Show score, uncertainty, μ curve, and failures in the terminal")
    report_parser.add_argument("--project", "-p", required=True)
    report_parser.add_argument("--run", help="Saved run name; defaults to latest")
    report_parser.add_argument("--failures", type=int, default=10, help="Number of failure pairs to print")
    report_parser.add_argument("--json", action="store_true", help="Complete machine-readable report, including all failures")
    add_report_exports(report_parser)
    report_parser.set_defaults(func=cmd_report)

    verify_parser = add_command("verify", "Check saved answers, coverage and score offline. Exit nonzero if evidence fails verification.")
    verify_parser.add_argument("--project", "-p", required=True)
    verify_parser.add_argument("--run", help="Saved evaluation ID. Defaults to the latest saved report.")
    verify_parser.add_argument("--json", action="store_true", help="Return the verification result as JSON")
    verify_parser.set_defaults(func=cmd_verify)

    from chameleon.comparison import register_compare
    register_compare(add_command)

    connect_parser = add_command("connect", "Send one explicit diagnostic request to the configured model")
    connect_parser.add_argument("--project", "-p", required=True)
    connect_parser.add_argument("--role", choices=("target", "generator"), default="target")
    connect_parser.add_argument("--provider", choices=generator_providers, type=distortion_provider_id)
    connect_parser.add_argument("--model")
    connect_parser.add_argument("--base-url")
    connect_parser.add_argument("--local-server", choices=list(LOCAL_SERVER_PRESETS))
    connect_parser.add_argument("--json", action="store_true", help="Print the actual diagnostic receipt as JSON")
    connect_parser.add_argument("--api-key-env")
    connect_parser.add_argument("--vault", action="store_true", help="Unlock the encrypted vault for this exact provider/endpoint")
    connect_parser.set_defaults(func=cmd_connect)

    # delete command
    delete_parser = add_command("delete", "Delete a project")
    delete_parser.add_argument("--project", "-p", required=True, help="Project name")
    delete_parser.add_argument("--force", "-f", action="store_true", help="Skip confirmation")
    delete_parser.set_defaults(func=cmd_delete)
    
    # edit command
    edit_parser = add_command("edit", "Edit project configuration")
    edit_parser.add_argument("--project", "-p", required=True, help="Project name")
    edit_parser.set_defaults(func=cmd_edit)
    
    # config command
    config_parser = add_command("config", "Show or update global configuration")
    config_parser.add_argument("--show", "-s", action="store_true", help="Show configuration")
    config_parser.add_argument("--project", "-p", help="Show this project's actual shared settings")
    config_parser.set_defaults(func=cmd_config)
    
    # help command
    help_parser = add_command("help", "Show help")
    help_parser.set_defaults(func=cmd_help, parser=parser)
    
    # Parse arguments
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        args.projects_dir = str(Path(args.projects_dir).expanduser())
    except RuntimeError:
        parser.error("Could not resolve the home directory in --projects-dir.")
    try:
        project_name = getattr(args, "project", None)
        if project_name is not None:
            validate_project_name(project_name)
            root = Path(args.projects_dir).resolve()
            if (root / project_name).resolve().parent != root:
                raise ValidationError("The project must be inside --projects-dir; external project symlinks are not supported.")
        if getattr(args, "failures", 0) < 0:
            raise ValidationError("--failures must be zero or greater.")
        if getattr(args, "limit", 1) < 1:
            raise ValidationError("--limit must be a positive integer.")
    except (OSError, RuntimeError, ValueError, ValidationError) as exc:
        print(f"Invalid command options. {exc}", file=sys.stderr)
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
