"""
Regulatory Compliance Agent
Main agent module supporting regulatory querying, summarization,
CMC compliance checking, deviation detection, and compliance scoring.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional
from pathlib import Path

from src.rag_engine import RAGEngine


class DeviationSeverity(Enum):
    """Severity levels for compliance deviations."""
    CRITICAL = "Critical"  # Approval blocking
    MAJOR = "Major"        # Must be corrected
    MINOR = "Minor"        # Clarity/formatting


@dataclass
class Deviation:
    """Represents a compliance deviation."""
    severity: DeviationSeverity
    cmc_section: str
    description: str
    regulatory_citation: str
    impact: str
    recommendation: str


@dataclass
class ComplianceScore:
    """Compliance scoring summary."""
    fda_score: float
    ich_score: float
    usp_score: float
    total_deviations: int
    critical_count: int
    major_count: int
    minor_count: int


class RegulatoryAgent:
    """
    Regulatory Compliance Agent for CMC compliance checking.
    
    Supports 5 modes:
    1. Regulatory Querying
    2. Guideline Summarization
    3. CMC Compliance Checking
    4. Deviation Detection
    5. Compliance Summary
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """Initialize the regulatory agent."""
        self.rag = RAGEngine(db_path=db_path)
    
    # =========================================================================
    # MODE 1: REGULATORY QUERYING
    # =========================================================================
    
    def query_regulatory(
        self,
        question: str,
        guideline_type: Optional[str] = None,
        k: int = 5
    ) -> dict:
        """
        Answer regulatory questions with citations.
        
        Args:
            question: The regulatory question
            guideline_type: Optional filter (FDA/ICH/USP)
            k: Number of sources to retrieve
            
        Returns:
            Dict with answer context and citations
        """
        # Retrieve relevant chunks
        chunks = self.rag.retrieve(question, k=k, guideline_type=guideline_type)
        
        if not chunks:
            return {
                'status': 'no_results',
                'message': 'No relevant regulatory information found for this query.',
                'sources': []
            }
        
        # Build response
        response_parts = []
        sources = []
        
        for i, chunk in enumerate(chunks, 1):
            response_parts.append(f"\n### Reference {i}: {chunk['source']} ({chunk['guideline_type']})\n")
            response_parts.append(chunk['text'])
            response_parts.append(f"\n*Relevance Score: {chunk['score']:.2f}*\n")
            
            if chunk['source'] not in [s['source'] for s in sources]:
                sources.append({
                    'source': chunk['source'],
                    'guideline_type': chunk['guideline_type'],
                    'score': chunk['score']
                })
        
        return {
            'status': 'success',
            'query': question,
            'response': '\n'.join(response_parts),
            'sources': sources,
            'chunk_count': len(chunks)
        }
    
    # =========================================================================
    # MODE 2: GUIDELINE SUMMARIZATION
    # =========================================================================
    
    def summarize_guideline(
        self,
        guideline_topic: str,
        guideline_type: Optional[str] = None,
        k: int = 10
    ) -> dict:
        """
        Summarize regulatory guidelines on a topic.
        
        Args:
            guideline_topic: Topic to summarize
            guideline_type: Optional filter (FDA/ICH/USP)
            k: Number of chunks to use for summary
            
        Returns:
            Dict with bullet-point summary and sources
        """
        chunks = self.rag.retrieve(guideline_topic, k=k, guideline_type=guideline_type)
        
        if not chunks:
            return {
                'status': 'no_results',
                'topic': guideline_topic,
                'summary': 'No relevant guidelines found for this topic.'
            }
        
        # Group by source
        by_source = {}
        for chunk in chunks:
            source = chunk['source']
            if source not in by_source:
                by_source[source] = {
                    'guideline_type': chunk['guideline_type'],
                    'texts': []
                }
            by_source[source]['texts'].append(chunk['text'])
        
        # Build summary structure
        summary_parts = [f"## Summary: {guideline_topic}\n"]
        
        for source, data in by_source.items():
            summary_parts.append(f"\n### {source} ({data['guideline_type']})\n")
            
            # Extract key points from texts
            all_text = '\n'.join(data['texts'])
            key_points = self._extract_key_points(all_text)
            
            for point in key_points[:5]:  # Top 5 points per source
                summary_parts.append(f"• {point}")
        
        return {
            'status': 'success',
            'topic': guideline_topic,
            'guideline_type': guideline_type,
            'summary': '\n'.join(summary_parts),
            'sources': list(by_source.keys())
        }
    
    def _extract_key_points(self, text: str, max_points: int = 10) -> list[str]:
        """Extract key bullet points from text."""
        import re
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Filter for sentences that look like requirements/recommendations
        key_indicators = [
            'shall', 'should', 'must', 'require', 'recommend',
            'specify', 'include', 'provide', 'establish', 'ensure',
            'limit', 'acceptable', 'criteria', 'specification'
        ]
        
        key_points = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 30 and len(sentence) < 500:
                if any(indicator in sentence.lower() for indicator in key_indicators):
                    # Clean up the sentence
                    sentence = re.sub(r'\s+', ' ', sentence)
                    if sentence not in key_points:
                        key_points.append(sentence)
        
        return key_points[:max_points]
    
    # =========================================================================
    # MODE 3: CMC COMPLIANCE CHECKING
    # =========================================================================
    
    def check_cmc_compliance(
        self,
        cmc_content: str,
        cmc_section: Optional[str] = None
    ) -> dict:
        """
        Check CMC document content against regulatory requirements.
        
        Args:
            cmc_content: The CMC document content to check
            cmc_section: Optional specific section (e.g., "3.2.S", "3.2.P")
            
        Returns:
            Dict with compliance analysis
        """
        # Identify key topics in CMC content
        topics = self._identify_cmc_topics(cmc_content, cmc_section)
        
        # Retrieve requirements for each topic
        all_requirements = []
        for topic in topics:
            reqs = self.rag.retrieve(topic, k=3)
            all_requirements.extend(reqs)
        
        # Analyze compliance
        compliance_checks = []
        
        for req in all_requirements:
            check_result = self._compare_requirement_to_content(
                requirement=req['text'],
                cmc_content=cmc_content,
                source=req['source'],
                guideline_type=req['guideline_type']
            )
            compliance_checks.append(check_result)
        
        # Calculate compliance score
        compliant_count = sum(1 for c in compliance_checks if c['status'] == 'compliant')
        total_checks = len(compliance_checks)
        
        return {
            'status': 'success',
            'cmc_section': cmc_section or 'General',
            'topics_analyzed': topics,
            'total_requirements_checked': total_checks,
            'compliant_count': compliant_count,
            'compliance_rate': compliant_count / total_checks if total_checks > 0 else 0,
            'checks': compliance_checks
        }
    
    def _identify_cmc_topics(self, content: str, section: Optional[str]) -> list[str]:
        """Identify regulatory topics mentioned in CMC content."""
        topics = []
        
        # CMC section mappings
        section_topics = {
            '3.2.S': ['drug substance', 'API', 'synthesis', 'characterization', 'impurities'],
            '3.2.P': ['drug product', 'formulation', 'manufacturing', 'excipients'],
            '3.2.P.2': ['formulation development', 'excipient compatibility'],
            '3.2.P.3': ['manufacturing process', 'batch formula', 'controls'],
            '3.2.P.5': ['specifications', 'analytical methods', 'acceptance criteria'],
            '3.2.P.8': ['stability', 'shelf life', 'storage conditions']
        }
        
        if section and section in section_topics:
            topics.extend(section_topics[section])
        
        # Keyword-based topic detection
        content_lower = content.lower()
        
        if 'liposome' in content_lower or 'vesicle' in content_lower:
            topics.append('liposome characterization')
            topics.append('particle size distribution')
        
        if 'stability' in content_lower:
            topics.append('stability testing requirements')
        
        if 'impurity' in content_lower or 'impurities' in content_lower:
            topics.append('impurity limits')
            topics.append('impurity identification')
        
        if 'specification' in content_lower:
            topics.append('product specifications')
        
        if 'analytical' in content_lower or 'method' in content_lower:
            topics.append('analytical method validation')
        
        # Ensure we have some default topics
        if not topics:
            topics = ['CMC requirements', 'drug product quality', 'manufacturing controls']
        
        return list(set(topics))  # Remove duplicates
    
    def _compare_requirement_to_content(
        self,
        requirement: str,
        cmc_content: str,
        source: str,
        guideline_type: str
    ) -> dict:
        """Compare a regulatory requirement against CMC content."""
        import re
        
        # Extract key terms from requirement
        req_lower = requirement.lower()
        content_lower = cmc_content.lower()
        
        # Check for presence of key requirements
        key_terms = []
        
        # Extract numeric requirements
        numeric_patterns = re.findall(r'(\d+(?:\.\d+)?)\s*(%|mg|mL|nm|μm|°C|months?|years?)', requirement)
        for value, unit in numeric_patterns:
            key_terms.append(f"{value}{unit}")
        
        # Check if terms are addressed
        addressed_terms = [term for term in key_terms if term.lower() in content_lower]
        
        # Simple compliance scoring
        if len(key_terms) == 0:
            # No specific numeric requirements, check for topic coverage
            status = 'addressed' if any(word in content_lower for word in req_lower.split()[:10]) else 'not_addressed'
        else:
            coverage = len(addressed_terms) / len(key_terms) if key_terms else 0
            status = 'compliant' if coverage >= 0.7 else 'partial' if coverage > 0 else 'not_addressed'
        
        return {
            'requirement_preview': requirement[:200] + '...' if len(requirement) > 200 else requirement,
            'source': source,
            'guideline_type': guideline_type,
            'status': status,
            'key_terms': key_terms,
            'addressed_terms': addressed_terms
        }
    
    # =========================================================================
    # MODE 4: DEVIATION DETECTION
    # =========================================================================
    
    def detect_deviations(
        self,
        cmc_content: str,
        cmc_section: Optional[str] = None
    ) -> list[Deviation]:
        """
        Detect and classify compliance deviations.
        
        Args:
            cmc_content: CMC document content
            cmc_section: Optional section identifier
            
        Returns:
            List of Deviation objects
        """
        # First, run compliance check
        compliance = self.check_cmc_compliance(cmc_content, cmc_section)
        
        deviations = []
        
        # Analyze each non-compliant check
        for check in compliance['checks']:
            if check['status'] in ['not_addressed', 'partial']:
                deviation = self._create_deviation(
                    check=check,
                    cmc_section=cmc_section or 'General',
                    cmc_content=cmc_content
                )
                deviations.append(deviation)
        
        return deviations
    
    def _create_deviation(
        self,
        check: dict,
        cmc_section: str,
        cmc_content: str
    ) -> Deviation:
        """Create a deviation object from a compliance check."""
        # Determine severity based on requirement type
        severity = self._assess_severity(check['requirement_preview'], check['guideline_type'])
        
        # Build deviation description
        if check['status'] == 'not_addressed':
            description = f"Required information not provided: {check['requirement_preview'][:100]}"
        else:
            description = f"Partially addressed: {check['requirement_preview'][:100]}. Missing terms: {check['key_terms']}"
        
        # Determine impact
        impact = self._assess_impact(severity, check['guideline_type'])
        
        # Generate recommendation
        recommendation = self._generate_recommendation(check, cmc_section)
        
        return Deviation(
            severity=severity,
            cmc_section=cmc_section,
            description=description,
            regulatory_citation=f"{check['guideline_type']}: {check['source']}",
            impact=impact,
            recommendation=recommendation
        )
    
    def _assess_severity(self, requirement: str, guideline_type: str) -> DeviationSeverity:
        """Assess the severity of a deviation."""
        req_lower = requirement.lower()
        
        # Critical indicators
        critical_terms = ['must', 'shall', 'required', 'mandatory', 'essential', 'critical']
        if any(term in req_lower for term in critical_terms):
            return DeviationSeverity.CRITICAL
        
        # Major indicators
        major_terms = ['should', 'recommend', 'expected', 'appropriate']
        if any(term in req_lower for term in major_terms):
            return DeviationSeverity.MAJOR
        
        # FDA requirements are generally more critical
        if guideline_type == 'FDA':
            return DeviationSeverity.MAJOR
        
        return DeviationSeverity.MINOR
    
    def _assess_impact(self, severity: DeviationSeverity, guideline_type: str) -> str:
        """Assess the impact of a deviation on approval."""
        if severity == DeviationSeverity.CRITICAL:
            return "This deviation is likely to block regulatory approval. Immediate correction required."
        elif severity == DeviationSeverity.MAJOR:
            return "This deviation must be corrected before approval. May result in deficiency letter."
        else:
            return "This is a minor issue that should be addressed but is unlikely to delay approval."
    
    def _generate_recommendation(self, check: dict, cmc_section: str) -> str:
        """Generate a corrective recommendation."""
        if check['status'] == 'not_addressed':
            return f"Add documentation addressing: {check['requirement_preview'][:150]}. Reference {check['source']} for specific requirements."
        else:
            missing = [t for t in check['key_terms'] if t not in check['addressed_terms']]
            return f"Complete the documentation by addressing: {', '.join(missing)}. Refer to {check['source']} for guidance."
    
    # =========================================================================
    # MODE 5: COMPLIANCE SUMMARY
    # =========================================================================
    
    def generate_compliance_summary(
        self,
        cmc_content: str,
        cmc_section: Optional[str] = None
    ) -> ComplianceScore:
        """
        Generate a comprehensive compliance summary with scores.
        
        Args:
            cmc_content: CMC document content
            cmc_section: Optional section identifier
            
        Returns:
            ComplianceScore object with breakdown
        """
        # Detect all deviations
        deviations = self.detect_deviations(cmc_content, cmc_section)
        
        # Count by severity
        critical_count = sum(1 for d in deviations if d.severity == DeviationSeverity.CRITICAL)
        major_count = sum(1 for d in deviations if d.severity == DeviationSeverity.MAJOR)
        minor_count = sum(1 for d in deviations if d.severity == DeviationSeverity.MINOR)
        
        # Calculate scores (100 - weighted penalties)
        # Critical: -25 each, Major: -10 each, Minor: -2 each
        base_score = 100
        
        fda_deviations = [d for d in deviations if 'FDA' in d.regulatory_citation]
        ich_deviations = [d for d in deviations if 'ICH' in d.regulatory_citation]
        usp_deviations = [d for d in deviations if 'USP' in d.regulatory_citation]
        
        fda_score = self._calculate_score(fda_deviations)
        ich_score = self._calculate_score(ich_deviations)
        usp_score = self._calculate_score(usp_deviations)
        
        return ComplianceScore(
            fda_score=fda_score,
            ich_score=ich_score,
            usp_score=usp_score,
            total_deviations=len(deviations),
            critical_count=critical_count,
            major_count=major_count,
            minor_count=minor_count
        )
    
    def _calculate_score(self, deviations: list[Deviation]) -> float:
        """Calculate compliance score from deviations."""
        if not deviations:
            return 100.0
        
        penalty = 0
        for d in deviations:
            if d.severity == DeviationSeverity.CRITICAL:
                penalty += 25
            elif d.severity == DeviationSeverity.MAJOR:
                penalty += 10
            else:
                penalty += 2
        
        return max(0.0, 100.0 - penalty)
    
    def format_compliance_report(
        self,
        cmc_content: str,
        cmc_section: Optional[str] = None
    ) -> str:
        """
        Generate a formatted compliance report.
        
        Args:
            cmc_content: CMC document content
            cmc_section: Optional section identifier
            
        Returns:
            Formatted markdown report
        """
        score = self.generate_compliance_summary(cmc_content, cmc_section)
        deviations = self.detect_deviations(cmc_content, cmc_section)
        
        report = []
        report.append("# CMC Compliance Report\n")
        report.append(f"**Section Analyzed:** {cmc_section or 'Full Document'}\n")
        
        report.append("\n## Compliance Scores\n")
        report.append(f"| Source | Score |")
        report.append(f"|--------|-------|")
        report.append(f"| FDA | {score.fda_score:.1f}% |")
        report.append(f"| ICH | {score.ich_score:.1f}% |")
        report.append(f"| USP | {score.usp_score:.1f}% |")
        
        report.append("\n## Deviation Summary\n")
        report.append(f"- **Total Deviations:** {score.total_deviations}")
        report.append(f"- **Critical:** {score.critical_count}")
        report.append(f"- **Major:** {score.major_count}")
        report.append(f"- **Minor:** {score.minor_count}")
        
        if deviations:
            report.append("\n## Detailed Deviations\n")
            
            for i, dev in enumerate(deviations, 1):
                severity_emoji = {
                    DeviationSeverity.CRITICAL: "🔴",
                    DeviationSeverity.MAJOR: "🟠",
                    DeviationSeverity.MINOR: "🟡"
                }
                
                report.append(f"\n### {i}. {severity_emoji[dev.severity]} {dev.severity.value}\n")
                report.append(f"**Section:** {dev.cmc_section}")
                report.append(f"**Description:** {dev.description}")
                report.append(f"**Citation:** {dev.regulatory_citation}")
                report.append(f"**Impact:** {dev.impact}")
                report.append(f"**Recommendation:** {dev.recommendation}")
        else:
            report.append("\n## ✅ No Deviations Found\n")
            report.append("The CMC content appears to address all checked regulatory requirements.")
        
        return '\n'.join(report)


if __name__ == "__main__":
    # Test the agent
    agent = RegulatoryAgent()
    
    # Test Mode 1: Regulatory Querying
    print("\n" + "="*60)
    print("MODE 1: REGULATORY QUERYING")
    print("="*60)
    
    result = agent.query_regulatory("What are the requirements for liposome particle size?")
    print(f"\nQuery: {result['query']}")
    print(f"Status: {result['status']}")
    print(f"Sources: {len(result['sources'])} found")
    
    # Test Mode 2: Summarization
    print("\n" + "="*60)
    print("MODE 2: GUIDELINE SUMMARIZATION")
    print("="*60)
    
    summary = agent.summarize_guideline("stability testing requirements")
    print(f"\nTopic: {summary['topic']}")
    print(f"Sources: {summary.get('sources', [])}")
