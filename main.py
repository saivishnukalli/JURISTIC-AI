import os
import sys
import pdfplumber
import json
import nltk
from nltk.tokenize import sent_tokenize
import re
from typing import Dict, List, Optional
import spacy
from spacy.matcher import Matcher
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import openai
from datetime import datetime

# Download required NLTK resources if not already present
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading nltk punkt...")
    nltk.download('punkt')

# Download required spaCy model if not already present
try:
    spacy.load("en_core_web_sm")
except OSError:
    print("Downloading spaCy 'en_core_web_sm' model...")
    os.system("python -m spacy download en_core_web_sm")

################################### EXISTING STAGES 1-7 CODE ###################################
# [Previous code from stages 1-7 remains the same]

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts all text from a PDF file."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Error: The file '{pdf_path}' was not found.")
        
    print(f"📄 Extracting text from '{pdf_path}'...")
    extracted_text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    extracted_text += text + "\n\n"
        print(f"✅ Text extraction complete. Extracted {len(extracted_text.split())} words.")
        return extracted_text
    except Exception as e:
        raise Exception(f"An error occurred during PDF extraction: {e}")

def preprocess_legal_text(text: str) -> List[str]:
    """Preprocesses legal text by tokenizing into sentences and cleaning."""
    sentences = sent_tokenize(text)
    cleaned_sentences = [re.sub(r'\s+', ' ', s).strip() for s in sentences if len(s.split()) > 5]
    print(f"✅ Text preprocessing complete. Document split into {len(cleaned_sentences)} sentences.")
    return cleaned_sentences

class LegalNER:
    def __init__(self):
        """Initializes the Legal NER system with spaCy and custom matchers."""
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("❌ spaCy model 'en_core_web_sm' not found. Please install it.")
            sys.exit()

        self.matcher = Matcher(self.nlp.vocab)
        self._add_legal_patterns()

    def _add_legal_patterns(self):
        """Adds custom patterns for specific legal entities."""
        self.matcher.add("LEGAL_SECTION", [
            [{"LOWER": {"IN": ["section", "sec", "article", "clause"]}}, {"IS_DIGIT": True}],
            [{"LOWER": {"IN": ["section", "sec", "article", "clause"]}}, {"TEXT": {"REGEX": r"\d+\.?\d*[a-zA-Z]?"}}]
        ])
        
        self.matcher.add("MONEY_VALUE", [
            [{"LIKE_NUM": True}, {"LOWER": {"IN": ["lakhs", "crores"]}}],
            [{"TEXT": {"IN": ["Rs.", "Rs"]}}, {"LIKE_NUM": True}],
            [{"ORTH": "₹"}, {"LIKE_NUM": True}]
        ])

    def _extract_obligations_and_penalties(self, doc):
        """Uses keyword and pattern-based rules to extract obligations and penalties."""
        obligations = []
        penalties = []
        
        obligation_keywords = ['shall', 'must', 'required', 'obligated', 'agrees to', 'duty to']
        penalty_keywords = ['breach', 'default', 'violation', 'penalty', 'fine', 'damages', 'terminate', 'indemnify']

        for sentence in doc.sents:
            sentence_lower = sentence.text.lower()
            
            if any(keyword in sentence_lower for keyword in obligation_keywords):
                obligations.append({'text': sentence.text, 'source': 'keyword'})
                
            if any(keyword in sentence_lower for keyword in penalty_keywords):
                penalties.append({'text': sentence.text, 'source': 'keyword'})
                
        return obligations, penalties

    def extract_entities(self, sentences: List[str]) -> Dict:
        """Extracts and organizes legal entities from a list of sentences."""
        all_entities = {
            'parties': [],
            'dates': [],
            'monetary_values': [],
            'obligations': [],
            'penalties': [],
            'sections': []
        }
        
        print("\n🔍 Extracting entities...")
        for sentence in sentences:
            doc = self.nlp(sentence)
            
            for ent in doc.ents:
                if ent.label_ == "PERSON" or ent.label_ == "ORG":
                    all_entities['parties'].append(ent.text)
                elif ent.label_ == "DATE":
                    all_entities['dates'].append(ent.text)
                elif ent.label_ == "MONEY":
                    all_entities['monetary_values'].append(ent.text)

            matches = self.matcher(doc)
            for match_id, start, end in matches:
                span = doc[start:end]
                if self.nlp.vocab.strings[match_id] == "LEGAL_SECTION":
                    all_entities['sections'].append(span.text)
                elif self.nlp.vocab.strings[match_id] == "MONEY_VALUE":
                    all_entities['monetary_values'].append(span.text)
            
            obligations, penalties = self._extract_obligations_and_penalties(doc)
            all_entities['obligations'].extend(obligations)
            all_entities['penalties'].extend(penalties)
            
        all_entities['parties'] = list(set(all_entities['parties']))
        all_entities['dates'] = list(set(all_entities['dates']))
        all_entities['monetary_values'] = list(set(all_entities['monetary_values']))
        
        print("✅ Entity extraction complete.")
        return all_entities

class LegalSummarizer:
    def __init__(self, entities: Dict, sentences: List[str]):
        """Initializes with extracted entities and preprocessed sentences."""
        self.entities = entities
        self.sentences = sentences
    
    def _calculate_score(self, sentence: str) -> float:
        """Calculates an importance score for a single sentence."""
        score = 0.0
        sentence_lower = sentence.lower()
        
        for party in self.entities.get('parties', []):
            if party.lower() in sentence_lower: score += 5
        for money in self.entities.get('monetary_values', []):
            if money.lower() in sentence_lower: score += 4
        for date in self.entities.get('dates', []):
            if date.lower() in sentence_lower: score += 3
        
        if any(clause['text'].lower() == sentence_lower for clause in self.entities.get('obligations', [])): score += 5
        if any(clause['text'].lower() == sentence_lower for clause in self.entities.get('penalties', [])): score += 7
        
        legal_keywords = ['agreement', 'contract', 'whereas', 'terminate', 'breach', 'litigation', 'jurisdiction']
        for keyword in legal_keywords:
            if keyword in sentence_lower: score += 2
            
        return score

    def generate_summary(self) -> Dict:
        """Generates a structured summary including key points and risk assessment."""
        print("📝 Generating document summary and risk assessment...")
        
        scores = {i: self._calculate_score(s) for i, s in enumerate(self.sentences)}
        top_indices = sorted(scores, key=scores.get, reverse=True)[:5]
        executive_summary = " ".join([self.sentences[i] for i in sorted(top_indices)])
        
        key_points = {
            'parties': self.entities.get('parties', [])[:5],
            'financial_terms': self.entities.get('monetary_values', [])[:5],
            'important_dates': self.entities.get('dates', [])[:5],
            'obligations': [o['text'] for o in self.entities.get('obligations', [])][:5],
            'penalties': [p['text'] for p in self.entities.get('penalties', [])][:5],
        }
        
        risk_score = 0
        if self.entities.get('penalties'): risk_score += 5 * len(self.entities['penalties'])
        if any(keyword in self.entities.get('penalties', []) for keyword in ['terminate', 'indemnify']): risk_score += 15
        if self.entities.get('obligations'): risk_score += 2 * len(self.entities['obligations'])
        
        risk_level = "LOW RISK"
        if risk_score >= 50: risk_level = "HIGH RISK"
        elif risk_score >= 20: risk_level = "MEDIUM RISK"

        risk_assessment = {
            'score': risk_score,
            'level': risk_level,
            'notes': []
        }
        if risk_level == "HIGH RISK":
            risk_assessment['notes'].append("Multiple severe penalty or termination clauses detected.")
        if risk_level == "MEDIUM RISK":
            risk_assessment['notes'].append("Significant number of obligations or financial terms present.")
            
        summary = {
            'executive_summary': executive_summary,
            'key_points': key_points,
            'risk_assessment': risk_assessment
        }
        
        print("✅ Summary generation complete.")
        return summary

################################### STAGE 8: LEGAL Q&A SYSTEM ###################################

class LegalQASystem:
    def __init__(self, document_text: str, sentences: List[str], entities: Dict, summary: Dict):
        """Initialize the Legal Q&A system with document data."""
        self.document_text = document_text
        self.sentences = sentences
        self.entities = entities
        self.summary = summary
        self.nlp = spacy.load("en_core_web_sm")
        
        # Initialize sentence transformer for semantic similarity
        try:
            self.sentence_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✅ Sentence transformer model loaded successfully.")
        except Exception as e:
            print(f"⚠️ Warning: Could not load sentence transformer: {e}")
            self.sentence_model = None
        
        # Create embeddings for document sentences
        if self.sentence_model:
            print("🔍 Creating document embeddings...")
            self.sentence_embeddings = self.sentence_model.encode(self.sentences)
        
        # Legal knowledge base
        self.legal_knowledge = self._initialize_legal_knowledge()
        
    def _initialize_legal_knowledge(self) -> Dict:
        """Initialize basic legal knowledge base."""
        return {
            'contract_law': {
                'breach_of_contract': {
                    'definition': 'A breach of contract occurs when one party fails to perform any obligation under the contract.',
                    'remedies': ['Damages', 'Specific performance', 'Cancellation and restitution', 'Injunction'],
                    'types': ['Material breach', 'Minor breach', 'Anticipatory breach', 'Actual breach']
                },
                'essential_elements': ['Offer', 'Acceptance', 'Consideration', 'Legal capacity', 'Legal purpose'],
                'defenses': ['Mistake', 'Duress', 'Undue influence', 'Fraud', 'Impossibility', 'Frustration']
            },
            'indian_laws': {
                'indian_contract_act_1872': {
                    'key_sections': {
                        'section_10': 'What agreements are contracts',
                        'section_73': 'Compensation for loss or damage caused by breach of contract',
                        'section_124': 'Contract of indemnity'
                    }
                },
                'companies_act_2013': {
                    'director_duties': ['Duty of care', 'Fiduciary duty', 'Duty to avoid conflicts of interest'],
                    'penalties': 'Varies from fines to imprisonment depending on the violation'
                }
            },
            'risk_factors': {
                'high_risk_terms': ['Unlimited liability', 'Personal guarantee', 'Liquidated damages', 'Force majeure exclusions'],
                'medium_risk_terms': ['Penalty clauses', 'Termination without notice', 'Indemnification clauses'],
                'protective_clauses': ['Limitation of liability', 'Force majeure', 'Dispute resolution', 'Governing law']
            }
        }
    
    def _find_relevant_sentences(self, query: str, top_k: int = 3) -> List[tuple]:
        """Find most relevant sentences from the document for a given query."""
        if not self.sentence_model:
            # Fallback to keyword matching
            return self._keyword_based_search(query, top_k)
        
        query_embedding = self.sentence_model.encode([query])
        similarities = cosine_similarity(query_embedding, self.sentence_embeddings)[0]
        
        # Get top-k most similar sentences
        top_indices = np.argsort(similarities)[::-1][:top_k]
        relevant_sentences = [(self.sentences[i], similarities[i]) for i in top_indices if similarities[i] > 0.1]
        
        return relevant_sentences
    
    def _keyword_based_search(self, query: str, top_k: int = 3) -> List[tuple]:
        """Fallback keyword-based search when sentence transformer is unavailable."""
        query_words = set(query.lower().split())
        scored_sentences = []
        
        for sentence in self.sentences:
            sentence_words = set(sentence.lower().split())
            overlap = len(query_words.intersection(sentence_words))
            if overlap > 0:
                score = overlap / len(query_words)
                scored_sentences.append((sentence, score))
        
        # Sort by score and return top-k
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        return scored_sentences[:top_k]
    
    def _analyze_incident_risks(self, incident_description: str) -> Dict:
        """Analyze legal risks and applicable laws for a described incident."""
        doc = self.nlp(incident_description.lower())
        risk_analysis = {
            'identified_risks': [],
            'applicable_laws': [],
            'recommended_actions': [],
            'risk_level': 'LOW'
        }
        
        # Risk indicators
        high_risk_keywords = ['breach', 'violation', 'default', 'negligence', 'fraud', 'misrepresentation', 
                              'discrimination', 'harassment', 'data breach', 'copyright infringement']
        medium_risk_keywords = ['delay', 'non-performance', 'dispute', 'disagreement', 'error', 'mistake']
        
        incident_lower = incident_description.lower()
        
        # Identify risks
        for keyword in high_risk_keywords:
            if keyword in incident_lower:
                risk_analysis['identified_risks'].append(f"Potential {keyword} issue")
                risk_analysis['risk_level'] = 'HIGH'
        
        for keyword in medium_risk_keywords:
            if keyword in incident_lower and risk_analysis['risk_level'] == 'LOW':
                risk_analysis['identified_risks'].append(f"Potential {keyword} issue")
                risk_analysis['risk_level'] = 'MEDIUM'
        
        # Suggest applicable laws based on context
        if any(word in incident_lower for word in ['contract', 'agreement', 'breach', 'performance']):
            risk_analysis['applicable_laws'].append('Indian Contract Act, 1872')
        
        if any(word in incident_lower for word in ['company', 'director', 'shareholder', 'corporate']):
            risk_analysis['applicable_laws'].append('Companies Act, 2013')
        
        if any(word in incident_lower for word in ['employee', 'worker', 'labor', 'workplace']):
            risk_analysis['applicable_laws'].append('Labour Laws (Industrial Disputes Act, 1947)')
        
        if any(word in incident_lower for word in ['consumer', 'product', 'service', 'defective']):
            risk_analysis['applicable_laws'].append('Consumer Protection Act, 2019')
        
        if any(word in incident_lower for word in ['data', 'privacy', 'personal information']):
            risk_analysis['applicable_laws'].append('Digital Personal Data Protection Act, 2023')
        
        # Recommend actions based on risk level
        if risk_analysis['risk_level'] == 'HIGH':
            risk_analysis['recommended_actions'] = [
                'Immediately consult with legal counsel',
                'Document all relevant communications and evidence',
                'Review applicable contracts and agreements',
                'Consider dispute resolution mechanisms',
                'Assess potential damages and liability exposure'
            ]
        elif risk_analysis['risk_level'] == 'MEDIUM':
            risk_analysis['recommended_actions'] = [
                'Review relevant legal obligations',
                'Attempt to resolve through negotiation',
                'Document the situation thoroughly',
                'Consider preventive measures for future'
            ]
        else:
            risk_analysis['recommended_actions'] = [
                'Monitor the situation',
                'Maintain proper documentation',
                'Follow standard procedures'
            ]
        
        return risk_analysis
    
    def _get_legal_knowledge_answer(self, query: str) -> Optional[str]:
        """Get answers from the legal knowledge base."""
        query_lower = query.lower()
        
        # Contract law queries
        if any(term in query_lower for term in ['breach', 'contract breach', 'breach of contract']):
            breach_info = self.legal_knowledge['contract_law']['breach_of_contract']
            return f"Breach of Contract: {breach_info['definition']} Common remedies include: {', '.join(breach_info['remedies'])}. Types of breach: {', '.join(breach_info['types'])}."
        
        if any(term in query_lower for term in ['essential elements', 'contract elements', 'valid contract']):
            elements = self.legal_knowledge['contract_law']['essential_elements']
            return f"Essential elements of a valid contract: {', '.join(elements)}."
        
        if any(term in query_lower for term in ['contract defenses', 'contract defense']):
            defenses = self.legal_knowledge['contract_law']['defenses']
            return f"Common contract defenses include: {', '.join(defenses)}."
        
        # Indian law specific queries
        if any(term in query_lower for term in ['indian contract act', 'contract act 1872']):
            return "The Indian Contract Act, 1872 governs contracts in India. Key sections include Section 10 (valid agreements), Section 73 (compensation for breach), and Section 124 (indemnity contracts)."
        
        if any(term in query_lower for term in ['companies act', 'company law']):
            return "The Companies Act, 2013 governs corporate entities in India. It covers incorporation, director duties, compliance requirements, and penalties for violations."
        
        # Risk-related queries
        if any(term in query_lower for term in ['high risk terms', 'dangerous clauses']):
            high_risk = self.legal_knowledge['risk_factors']['high_risk_terms']
            return f"High-risk contract terms to watch for: {', '.join(high_risk)}."
        
        return None
    
    def answer_question(self, query: str) -> Dict:
        """Main method to answer questions about the document or general legal topics."""
        print(f"\n🤖 Processing query: '{query}'")
        
        response = {
            'query': query,
            'answer': '',
            'source': '',
            'confidence': 0.0,
            'relevant_sections': [],
            'timestamp': datetime.now().isoformat()
        }
        
        # First, check if it's an incident analysis request
        if any(term in query.lower() for term in ['incident', 'situation', 'happened', 'occurred', 'case']):
            if 'what are the risks' in query.lower() or 'legal implications' in query.lower():
                # Extract the incident description (assuming it's after keywords like "incident:", "situation:", etc.)
                incident_desc = query
                risk_analysis = self._analyze_incident_risks(incident_desc)
                
                response['answer'] = self._format_risk_analysis(risk_analysis)
                response['source'] = 'incident_analysis'
                response['confidence'] = 0.8
                return response
        
        # Check if it's a document-specific question
        relevant_sentences = self._find_relevant_sentences(query)
        
        if relevant_sentences and relevant_sentences[0][1] > 0.3:  # High confidence threshold
            # Document-specific answer
            answer_parts = []
            for sentence, score in relevant_sentences:
                answer_parts.append(sentence)
                response['relevant_sections'].append({'text': sentence, 'confidence': float(score)})
            
            response['answer'] = ' '.join(answer_parts)
            response['source'] = 'document'
            response['confidence'] = float(relevant_sentences[0][1])
            
        else:
            # Try to answer from legal knowledge base
            knowledge_answer = self._get_legal_knowledge_answer(query)
            
            if knowledge_answer:
                response['answer'] = knowledge_answer
                response['source'] = 'legal_knowledge'
                response['confidence'] = 0.7
            else:
                # Provide a general response
                response['answer'] = self._generate_general_legal_response(query)
                response['source'] = 'general'
                response['confidence'] = 0.5
        
        return response
    
    def _format_risk_analysis(self, risk_analysis: Dict) -> str:
        """Format risk analysis into a readable response."""
        formatted = f"**Risk Level: {risk_analysis['risk_level']}**\n\n"
        
        if risk_analysis['identified_risks']:
            formatted += "**Identified Risks:**\n"
            for risk in risk_analysis['identified_risks']:
                formatted += f"• {risk}\n"
            formatted += "\n"
        
        if risk_analysis['applicable_laws']:
            formatted += "**Applicable Laws:**\n"
            for law in risk_analysis['applicable_laws']:
                formatted += f"• {law}\n"
            formatted += "\n"
        
        if risk_analysis['recommended_actions']:
            formatted += "**Recommended Actions:**\n"
            for action in risk_analysis['recommended_actions']:
                formatted += f"• {action}\n"
        
        return formatted
    
    def _generate_general_legal_response(self, query: str) -> str:
        """Generate a general legal response when specific information isn't available."""
        query_lower = query.lower()
        
        if any(term in query_lower for term in ['liability', 'responsible', 'damages']):
            return "Liability depends on the specific circumstances, applicable laws, and contractual obligations. It's recommended to consult with a legal professional for specific situations."
        
        if any(term in query_lower for term in ['rights', 'legal rights']):
            return "Legal rights vary based on the context (contractual, statutory, constitutional). Please specify the area of law or situation for more detailed information."
        
        if any(term in query_lower for term in ['penalty', 'punishment', 'fine']):
            return "Penalties for legal violations depend on the specific law violated and can range from fines to imprisonment. The severity depends on the nature and extent of the violation."
        
        return "I don't have specific information about this topic in the current document or knowledge base. Please consult with a legal professional for detailed advice on this matter."
    
    def start_interactive_session(self):
        """Start an interactive Q&A session."""
        print("\n" + "="*80)
        print("🤖 LEGAL Q&A SYSTEM - INTERACTIVE SESSION")
        print("="*80)
        print("Ask questions about:")
        print("1. The analyzed legal document")
        print("2. General legal concepts and Indian law")
        print("3. Risk analysis for incidents or situations")
        print("\nType 'exit' to quit, 'summary' to see document summary")
        print("="*80)
        
        while True:
            try:
                query = input("\n❓ Your question: ").strip()
                
                if query.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Thank you for using the Legal Q&A system!")
                    break
                
                if query.lower() == 'summary':
                    self._display_document_summary()
                    continue
                
                if not query:
                    print("Please enter a question.")
                    continue
                
                response = self.answer_question(query)
                
                print(f"\n💡 **Answer** (Source: {response['source']}, Confidence: {response['confidence']:.2f}):")
                print("-" * 60)
                print(response['answer'])
                
                if response['relevant_sections']:
                    print(f"\n📄 **Relevant Document Sections:**")
                    for section in response['relevant_sections'][:2]:  # Show top 2
                        print(f"• {section['text'][:200]}..." if len(section['text']) > 200 else f"• {section['text']}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Session interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error processing question: {e}")
    
    def _display_document_summary(self):
        """Display the document summary."""
        print("\n📋 **DOCUMENT SUMMARY**")
        print("-" * 40)
        print("**Executive Summary:**")
        print(self.summary['executive_summary'])
        
        print("\n**Key Points:**")
        for key, value in self.summary['key_points'].items():
            if value:  # Only show non-empty categories
                print(f"• {key.replace('_', ' ').title()}: {', '.join(str(v) for v in value[:3])}")
        
        print(f"\n**Risk Assessment:** {self.summary['risk_assessment']['level']}")
        if self.summary['risk_assessment']['notes']:
            for note in self.summary['risk_assessment']['notes']:
                print(f"• {note}")

################################### UPDATED MAIN EXECUTION ###################################

def main(pdf_path: str):
    """Main function to run the entire legal document analysis pipeline with Q&A."""
    try:
        # Steps 1-7: Extract, analyze, and summarize
        original_text = extract_text_from_pdf(pdf_path)
        sentences = preprocess_legal_text(original_text)
        
        if not sentences:
            print("❌ No valid sentences found in the document. Exiting.")
            return

        ner_extractor = LegalNER()
        entities = ner_extractor.extract_entities(sentences)
        
        summarizer = LegalSummarizer(entities, sentences)
        final_summary = summarizer.generate_summary()
        
        # Display summary (from previous stages)
        print("\n" + "="*80)
        print("📋 DOCUMENT ANALYSIS COMPLETE")
        print("="*80)
        print("\n📝 Executive Summary:")
        print(final_summary['executive_summary'])
        
        print("\n🔑 Key Points:")
        for key, value in final_summary['key_points'].items():
            if value:  # Only show non-empty categories
                print(f"  • {key.title()}: {', '.join(str(v) for v in value[:3])}")
            
        print("\n⚠️ Risk Assessment:")
        print(f"  • Overall Risk Level: {final_summary['risk_assessment']['level']}")
        print(f"  • Risk Score: {final_summary['risk_assessment']['score']}")
        if final_summary['risk_assessment']['notes']:
            print("  • Notes:")
            for note in final_summary['risk_assessment']['notes']:
                print(f"    - {note}")
        
        # Save analysis report
        output_file = "legal_analysis_report.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(final_summary, f, indent=4, ensure_ascii=False)
        print(f"\n✅ Analysis report saved to '{output_file}'")
        
        # Stage 8: Initialize Q&A System
        print("\n🚀 Initializing Legal Q&A System...")
        qa_system = LegalQASystem(original_text, sentences, entities, final_summary)
        
        # Start interactive session
        qa_system.start_interactive_session()

    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"❌ A critical error occurred: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python legal_analysis_stage8.py <path_to_pdf>")
        print("\nRequired packages:")
        print("pip install pdfplumber nltk spacy sentence-transformers scikit-learn numpy")
        print("python -m spacy download en_core_web_sm")
        sys.exit(1)
    
    pdf_file_path = sys.argv[1]
    main(pdf_file_path)