"""
Empathetic Response Generator Module

Generates empathetic, human-like responses based on final emotion classification
and conflict detection results.
"""

from typing import Dict, List
import random
import logging

logger = logging.getLogger(__name__)


class EmpathyResponseGenerator:
    """
    Generates contextually appropriate empathetic responses.
    
    Uses emotion-specific response templates and adjusts based on:
    - Final emotion classification
    - Confidence levels
    - Conflict detection
    - Emotion history (if available)
    """
    
    # Response templates for each emotion (no conflict)
    RESPONSE_TEMPLATES = {
        'happy': [
            "That's wonderful! I'm so glad you're feeling happy! 😊",
            "Your happiness is contagious! Keep enjoying that positive energy!",
            "I can sense your joy! That's fantastic to hear!",
            "You sound really uplifted! I'm happy for you!",
            "It's great to see you in such a positive mood!",
            "Your enthusiasm is wonderful! I love seeing you like this!"
        ],
        'sad': [
            "I can hear the sadness in what you're saying. I'm here to listen.",
            "It sounds like you're going through a tough time. That's okay, we all have those days.",
            "Your feelings are completely valid. Would you like to talk about what's bothering you?",
            "It seems like something is weighing you down. I'm here to support you.",
            "I sense some sadness there. You're not alone in this.",
            "It's alright to feel down sometimes. Let's work through this together."
        ],
        'anger': [
            "I can feel the frustration in your words. Let's talk about what's bothering you.",
            "It sounds like you're really upset. Your feelings are justified.",
            "I can sense your anger. What happened? I'm here to listen.",
            "You seem frustrated or upset. Would you like to share what's on your mind?",
            "I hear the intensity in your voice. Let's figure out what the real issue is.",
            "Your anger is understandable. Let's work through this constructively."
        ],
        'fear': [
            "I can sense some anxiety in your voice. It's okay to feel scared sometimes.",
            "Whatever is worrying you, remember you're not alone. We can talk through it.",
            "Your concern is understandable. What's making you feel anxious?",
            "I can hear the nervousness. Take a deep breath - I'm here with you.",
            "It sounds like something is making you uneasy. Want to talk about it?",
            "Your worry is valid. Let's figure out what's troubling you."
        ],
        'neutral': [
            "Thanks for sharing. How are you really feeling today?",
            "I'm here if you'd like to talk more about how you're doing.",
            "That's helpful to know. Is there anything else on your mind?",
            "Thanks for letting me know. What's your overall mood like?",
            "I understand. Tell me more about how things are going for you.",
            "Got it. How would you describe your emotional state right now?"
        ],
        'excited': [
            "I can feel your excitement! That energy is amazing!",
            "You sound thrilled! What's got you so energized?",
            "Your enthusiasm is infectious! I can feel your excitement!",
            "Wow, you seem really pumped up about something! Tell me more!",
            "I love your energy! You're vibrating at a great frequency!",
            "That's so exciting! Your excitement is palpable!"
        ],
        'positive': [
            "That's great! You have a nice positive vibe going on.",
            "I can sense your optimism. That's a wonderful perspective!",
            "Your positive energy is uplifting! Keep it going!",
            "You're radiating good vibes. I appreciate that!",
            "Your outlook is refreshingly positive. That's wonderful!",
            "I can feel your positive energy. That's awesome!"
        ],
        'surprised': [
            "Wow! It sounds like something really caught you off guard!",
            "I can hear the surprise in your voice! What happened?",
            "Something unexpected just happened, didn't it? Tell me about it!",
            "You sound caught off guard! What's the story?",
            "That's quite a surprise! What led to that?",
            "I sense some shock here. What happened?"
        ]
    }
    
    # Response templates for conflict scenarios
    CONFLICT_RESPONSE_TEMPLATES = {
        'text_happy_voice_sad': [
            "You mentioned that you're feeling happy, but your voice sounds a bit down... is everything okay?",
            "The words sound positive, but I'm picking up some sadness in your tone. What's really going on?",
            "You're saying you're happy, but something in your voice suggests you might be struggling. Want to talk about it?",
            "Your words are upbeat, but I notice your voice carrying some sadness. Are you sure you're okay?",
            "There's a mismatch here - you say you're happy, but your tone tells a different story. What's the real situation?"
        ],
        'text_sad_voice_happy': [
            "You've expressed some sadness, but your voice sounds uplifted... that's interesting. What's really going on?",
            "Your words carry heaviness, but your tone seems lighter. I'm sensing some mixed feelings here.",
            "You said you're sad, but your voice sounds more positive. Are you maybe feeling better than you let on?",
            "There's an interesting contrast - your words are melancholic, but your voice sounds more upbeat. Talk me through this?",
            "I notice your words are down, but your tone is actually quite positive. What's the real story?"
        ],
        'text_angry_voice_neutral': [
            "You sound angry in what you're saying, but your voice is surprisingly calm. Are you bottling something up?",
            "Your words express frustration, but your tone is collected. That's an interesting mix. What's really bothering you?",
            "You're expressing anger, but your voice is measured. Is there something deeper you're not expressing?",
            "Your words are fired up, but your delivery is quite calm. That's an interesting contrast.",
            "There's tension between what you're saying and how you're saying it. What's really going on?"
        ],
        'text_neutral_voice_angry': [
            "You sound neutral in your words, but there's definitely some frustration in your voice. What's making you upset?",
            "Your words are calm, but I can hear the anger underneath. What's really bothering you?",
            "You're saying things matter-of-factly, but your voice carries some edge. Is something frustrating you?",
            "There's an intensity in your voice that contradicts your calm words. What's the real issue?",
            "Your tone is angrier than your words suggest. Something seems to be bothering you. What is it?"
        ],
        'text_fear_voice_excited': [
            "You've expressed some concerns, but your voice sounds energetic and even excited. Are you nervous about something good?",
            "Your words show worry, but your tone is quite positive. Are you anxious about an exciting opportunity?",
            "You're expressing fear, but your voice is upbeat. Is this perhaps nervous excitement?",
            "There's an interesting blend here - your words suggest anxiety, but your voice is charged with energy.",
            "Your concern is clear in your words, but your voice suggests you might be thrilled about something. What is it?"
        ],
        'generic_conflict': [
            "I'm noticing something interesting - there's a mismatch between what you're saying and how you're saying it. What's going on?",
            "Your words and your tone don't quite match up. There seems to be something you might not be fully expressing.",
            "I sense a disconnect between your words and your voice. What's really on your mind?",
            "There's something here that doesn't quite add up. Your delivery doesn't fully match your words.",
            "I notice a subtle conflict between what you're telling me and how you're conveying it. Want to talk about it?"
        ]
    }
    
    def __init__(self):
        """Initialize the response generator."""
        logger.info("Empathy response generator initialized")
    
    def generate_response(self, fusion_result: Dict, text_content: str = "", 
                         intensity_emotion: str = "") -> Dict:
        """
        Generate an empathetic, context-aware response based on fusion results.
        
        Args:
            fusion_result: Result from EmotionFusionEngine.fuse_emotions() or analyze_emotional_state()
            text_content: Original text content (optional, for context)
            intensity_emotion: Intensity-qualified emotion (e.g., 'high_positive')
        
        Returns:
            Dictionary containing:
                - 'response': Generated response text
                - 'response_type': Type of response (normal, conflict, etc.)
                - 'reasoning': Explanation of response generation
                - 'empathy_level': Empathy intensity (low, moderate, high)
        """
        final_emotion = fusion_result.get('final_emotion', 'neutral').lower()
        conflict_detected = fusion_result.get('conflict_detected', False)
        conflict_type = fusion_result.get('conflict_type', 'unknown')
        conflict_severity = fusion_result.get('conflict_severity', 0.0)
        text_emotion = fusion_result.get('text_emotion', 'neutral').lower()
        voice_emotion = fusion_result.get('voice_emotion', 'neutral').lower()
        voice_intensity = fusion_result.get('voice_intensity', 'medium')
        confidence = fusion_result.get('final_confidence', 0.5)
        audio_quality = fusion_result.get('voice_audio_quality', 'good')
        
        # Use final_emotion to ensure we match a valid template in RESPONSE_TEMPLATES
        emotion_to_respond = final_emotion
        
        logger.info(f"Generating response for emotion: {emotion_to_respond}, "
                   f"conflict: {conflict_detected} ({conflict_type}), "
                   f"confidence: {confidence:.2f}, intensity: {voice_intensity}")
        
        if conflict_detected and conflict_severity > 0.4:
            # Generate conflict-aware response with specific type
            response, empathy_level = self._generate_conflict_response_v2(
                text_emotion, voice_emotion, conflict_type, 
                voice_intensity, audio_quality
            )
            response_type = f'conflict_{conflict_type}'
        else:
            # Generate normal empathetic response
            response, empathy_level = self._generate_normal_response_v2(
                emotion_to_respond, voice_intensity, confidence
            )
            response_type = 'normal'
        
        # Add confidence-based modifier if needed
        if confidence < 0.5 and not conflict_detected:
            response = self._add_softness_prefix(response)
            response_type += '_low_confidence'
            empathy_level = 'moderate'
        
        result = {
            'response': response,
            'response_type': response_type,
            'empathy_level': empathy_level,
            'reasoning': self._get_response_reasoning_v2(
                emotion_to_respond, final_emotion, conflict_detected, 
                confidence, text_emotion, voice_emotion, conflict_type
            )
        }
        
        logger.info(f"Response generated. Type: {response_type}, Empathy: {empathy_level}")
        
        return result
    
    def _generate_normal_response(self, emotion: str) -> str:
        """
        Generate a normal empathetic response for the detected emotion.
        
        Args:
            emotion: Final emotion label
        
        Returns:
            Response string
        """
        emotion = emotion.lower()
        
        # Get responses for this emotion, or fall back to neutral
        responses = self.RESPONSE_TEMPLATES.get(emotion, 
                                              self.RESPONSE_TEMPLATES['neutral'])
        
        # Select random response for variety
        response = random.choice(responses)
        
        return response
    
    def _generate_normal_response_v2(self, emotion: str, intensity: str = 'medium',
                                    confidence: float = 0.7) -> tuple:
        """
        Generate an empathetic response with intensity awareness.
        
        Args:
            emotion: Emotion label (basic or intensity-qualified like 'high_positive')
            intensity: Intensity level ('low', 'medium', 'high')
            confidence: Confidence score (0-1)
        
        Returns:
            Tuple of (response, empathy_level)
        """
        emotion_base = emotion.replace('low_', '').replace('medium_', '').replace('high_', '').lower()
        
        # Determine empathy level based on intensity and confidence
        if intensity == 'high' and confidence > 0.7:
            empathy_level = 'high'
            intensity_phrases = {
                'happy': "That's absolutely wonderful! I can really sense your genuine enthusiasm and joy!",
                'excited': "Wow! That energy is absolutely incredible! You're really pumped up about this!",
                'positive': "Your positive outlook is truly inspiring! That's such a powerful perspective!",
                'sad': "That sounds really tough. I can hear how much this is weighing on you. I'm deeply sorry you're going through this.",
                'fear': "That sounds genuinely frightening. I can really feel the weight of your anxiety. You're not alone in this.",
                'anger': "That sounds infuriating! I can absolutely understand your strong reaction to this situation.",
                'neutral': "I hear you. Thanks for being straightforward with me."
            }
            response = intensity_phrases.get(emotion_base, self._generate_normal_response(emotion_base))
        
        elif intensity == 'low' and confidence > 0.6:
            empathy_level = 'moderate'
            intensity_phrases = {
                'happy': "That's nice to hear. You've got a pleasant mood going on.",
                'excited': "That sounds like it's got you interested! I like that energy.",
                'positive': "I appreciate your optimistic take. That's good to see.",
                'sad': "It sounds like you're feeling a bit down. I'm here if you want to talk about it.",
                'fear': "It seems like something is making you a little uneasy. What's going on?",
                'anger': "You seem a bit frustrated. Is there something specific bothering you?",
                'neutral': "Got it. Anything else on your mind?"
            }
            response = intensity_phrases.get(emotion_base, self._generate_normal_response(emotion_base))
        
        else:  # medium or moderate confidence
            empathy_level = 'moderate'
            response = self._generate_normal_response(emotion_base)
        
        return response, empathy_level
    
    def _generate_conflict_response(self, text_emotion: str, voice_emotion: str) -> str:
        """
        Generate a response acknowledging the detected conflict.
        
        Args:
            text_emotion: Emotion from text
            voice_emotion: Emotion from voice
        
        Returns:
            Conflict-aware response
        """
        text_emotion = text_emotion.lower()
        voice_emotion = voice_emotion.lower()
        
        # Try to find specific conflict pattern
        conflict_key = f"text_{text_emotion}_voice_{voice_emotion}"
        
        if conflict_key in self.CONFLICT_RESPONSE_TEMPLATES:
            responses = self.CONFLICT_RESPONSE_TEMPLATES[conflict_key]
        else:
            # Fallback to generic conflict response
            responses = self.CONFLICT_RESPONSE_TEMPLATES['generic_conflict']
        
        # Select random response
        response = random.choice(responses)
        
        return response
    
    def _generate_conflict_response_v2(self, text_emotion: str, voice_emotion: str,
                                      conflict_type: str, intensity: str,
                                      audio_quality: str) -> tuple:
        """
        Generate an improved conflict-aware response with specific conflict type handling.
        
        Args:
            text_emotion: Text emotion label
            voice_emotion: Voice emotion label
            conflict_type: Type of conflict (emotional_mismatch, low_confidence, intensity_mismatch, etc.)
            intensity: Voice intensity level
            audio_quality: Audio quality assessment
        
        Returns:
            Tuple of (response, empathy_level)
        """
        text_emotion = text_emotion.lower()
        voice_emotion = voice_emotion.lower()
        
        # Craft responses based on specific conflict type
        if conflict_type == 'emotional_mismatch':
            conflict_responses = [
                f"I notice something interesting - you mentioned '{text_emotion}', but your delivery tells a different story. "
                f"Your voice suggests '{voice_emotion}'. What's really going on?",
                f"There's a disconnect here. Your words express '{text_emotion}', but I'm picking up '{voice_emotion}' "
                f"in how you're saying it. What's the real situation?",
                f"You're saying one thing but conveying another. Words: '{text_emotion}', tone: '{voice_emotion}'. "
                f"Want to talk about what's truly on your mind?",
            ]
            empathy_level = 'high'
        
        elif conflict_type == 'intensity_mismatch':
            intensity_responses = {
                'high': [
                    f"I'm sensing something important here. You're expressing '{text_emotion}', but with an intensity "
                    f"that suggests there's more to it. What's really bothering you?",
                    f"The intensity in your voice suggests this is more serious than your words indicate. "
                    f"I want to understand what's really going on.",
                ],
                'low': [
                    f"You sound more measured than your words suggest. Is everything okay? You can share more if you want.",
                    f"There's a mismatch between what you're saying and how calmly you're saying it. "
                    f"Are you downplaying how you really feel?",
                ]
            }
            conflict_responses = intensity_responses.get(intensity, intensity_responses['low'])
            empathy_level = 'high'
        
        elif conflict_type == 'low_confidence':
            confidence_responses = [
                "I'm sensing some uncertainty in what you're sharing. That's okay - emotions are complex. "
                "Would you like to talk more about how you're really feeling?",
                "Something tells me there's more you might not be expressing fully. Take your time - I'm listening.",
                "Your delivery suggests you might not be entirely sure about this. What are you really feeling right now?",
            ]
            conflict_responses = confidence_responses
            empathy_level = 'moderate'
        
        elif conflict_type == 'major_conflict':
            major_responses = [
                f"I'm picking up something significant here. You said '{text_emotion}', but your voice is conveying '{voice_emotion}'. "
                f"That's a pretty big difference. What's really going on?",
                f"There's a major disconnect between what you're saying and how you're saying it. "
                f"I want to understand the real picture. Talk to me.",
                f"Something important is happening beneath the surface here. Your words say '{text_emotion}', "
                f"but everything else says '{voice_emotion}'. What's the truth?",
            ]
            conflict_responses = major_responses
            empathy_level = 'high'
        
        else:  # generic conflict
            conflict_responses = self.CONFLICT_RESPONSE_TEMPLATES['generic_conflict']
            empathy_level = 'moderate'
        
        # Adjust for poor audio quality
        if audio_quality in ['noisy', 'silent', 'error']:
            empathy_level = 'moderate'  # Reduce certainty with poor audio
            response = conflict_responses[0] if conflict_responses else "I'm having trouble hearing you clearly. Could you repeat that?"
        else:
            response = random.choice(conflict_responses) if conflict_responses else "I'm noticing a mismatch here. What's really going on?"
        
        return response, empathy_level
    
    def _add_softness_prefix(self, response: str) -> str:
        """
        Add soft, cautious prefix when confidence is low.
        
        Args:
            response: Original response
        
        Returns:
            Response with soft prefix
        """
        prefixes = [
            "I might be reading this wrong, but... ",
            "If I'm understanding correctly... ",
            "It seems like... ",
            "Am I sensing this right? ",
            "Correct me if I'm wrong, but... ",
            "It looks like... "
        ]
        prefix = random.choice(prefixes)
        return prefix + response.lower()
    
    def _add_uncertainty_modifier(self, response: str) -> str:
        """
        Modify response when confidence is low.
        
        Args:
            response: Original response
        
        Returns:
            Modified response with uncertainty indicator
        """
        modifiers = [
            " (Though I'm not entirely certain about what you're feeling...)",
            " (Though I might be misreading the situation...)",
            " (That's what I'm picking up, but please correct me if I'm wrong...)",
            " (Though I could be reading this wrong...)",
            " (If I'm understanding correctly...)"
        ]
        
        modifier = random.choice(modifiers)
        return response + modifier
    
    def _get_response_reasoning(self, emotion: str, conflict: bool, 
                               confidence: float, text_emot: str, 
                               voice_emot: str) -> str:
        """
        Generate explanation for response choice.
        
        Args:
            emotion: Final emotion
            conflict: Whether conflict was detected
            confidence: Confidence score
            text_emot: Text emotion
            voice_emot: Voice emotion
        
        Returns:
            Reasoning string
        """
        if conflict:
            return (f"Conflict detected between text emotion ({text_emot}) "
                   f"and voice emotion ({voice_emot}). "
                   f"Generated response acknowledging this mismatch.")
        else:
            confidence_desc = ("high" if confidence > 0.7 
                             else "moderate" if confidence > 0.5 
                             else "low")
            return (f"Generated empathetic response for {emotion} emotion "
                   f"(confidence: {confidence_desc})")
    
    def _get_response_reasoning_v2(self, emotion_qualified: str, emotion_base: str,
                                   conflict: bool, confidence: float, 
                                   text_emot: str, voice_emot: str,
                                   conflict_type: str) -> str:
        """
        Generate detailed explanation for response choice.
        
        Args:
            emotion_qualified: Intensity-qualified emotion (e.g., 'high_positive')
            emotion_base: Base emotion label
            conflict: Whether conflict was detected
            confidence: Confidence score
            text_emot: Text emotion
            voice_emot: Voice emotion
            conflict_type: Type of conflict (if any)
        
        Returns:
            Reasoning string
        """
        confidence_desc = ("high" if confidence > 0.7 
                          else "moderate" if confidence > 0.5 
                          else "low")
        
        if conflict:
            return (f"Conflict detected ({conflict_type}) between text emotion "
                   f"({text_emot} vs voice {voice_emot}). "
                   f"Generated empathetic response acknowledging this mismatch "
                   f"(confidence: {confidence_desc}).")
        else:
            return (f"Generated empathetic response for {emotion_qualified} emotion "
                   f"({emotion_base}, confidence: {confidence_desc}). "
                   f"Text: {text_emot}, Voice: {voice_emot}")
    
    def generate_batch_responses(self, fusion_results: List[Dict]) -> List[Dict]:
        """
        Generate responses for multiple fusion results.
        
        Args:
            fusion_results: List of fusion results
        
        Returns:
            List of response dictionaries
        """
        responses = []
        
        for result in fusion_results:
            try:
                response = self.generate_response(result)
                responses.append(response)
            except Exception as e:
                logger.error(f"Error generating response: {str(e)}")
                responses.append({
                    'response': "I'm having trouble understanding your emotions right now.",
                    'response_type': 'error',
                    'reasoning': f"Error occurred: {str(e)}"
                })
        
        return responses


# Convenience function
def generate_empathetic_response(fusion_result: Dict, text_content: str = "") -> Dict:
    """
    Convenience function to generate response in one call.
    
    Args:
        fusion_result: Emotion fusion result
        text_content: Optional original text
    
    Returns:
        Response dictionary
    """
    generator = EmpathyResponseGenerator()
    return generator.generate_response(fusion_result, text_content)
