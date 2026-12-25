IMPORTANT: I want the exact same CSS design and colour scheme from my previous ChatGPT conversation for Universal RAG Assistant 2.0.

Use these exact colours:

- Main background: `#101722`
- Sidebar: `#151F2D`
- User message background: `#214C4A` and `#193C40`
- Assistant message background: `#273548` and `#202D3E`
- User border: `#347D76`
- Assistant border: `#40536A`
- Text: `#F1F5F9`
- Accent: `#20D6B5`

Do not invent a different theme or colour palette.

Only update CSS. Preserve all Python logic and functionality. Return the complete updated app.py.

I have an existing Python Streamlit RAG chatbot project. The application is already working correctly.

I want you to improve ONLY the CSS styling of my application.

**STRICT RULES — MUST FOLLOW:**

1. Do NOT change my existing Python logic.
2. Do NOT modify, remove, rename, or rewrite any Python functions.
3. Do NOT change imports, variables, session state, or application flow.
4. Do NOT change document upload, processing, embedding, ChromaDB, Ollama, retrieval, or answer generation.
5. Do NOT change `st.chat_message()`, `st.chat_input()`, or other Streamlit functionality.
6. Do NOT add new features or remove existing features.
7. Do NOT change existing text, labels, buttons, or sidebar sections.
8. Only modify the CSS inside my existing `st.markdown()` style block.
9. Use stable Streamlit selectors such as `data-testid` where appropriate. Avoid generated Emotion class names.
10. Make sure CSS styles both the outer chat message container and its inner content so unwanted black backgrounds are removed.

**DESIGN REQUIREMENTS:**

- Professional, modern dark theme.
- Background: dark charcoal/navy.
- User message: subtle dark teal background.
- AI assistant message: soft charcoal/slate background.
- Message text: clearly readable white.
- Rounded message corners.
- Subtle borders and shadows.
- Professional chat input with matching colours.
- No completely black message backgrounds.
- Consistent styling across the entire application.

**MOST IMPORTANT:**

Before editing, inspect my complete existing code. Preserve 100% of the original Python functionality.

Return the COMPLETE updated `app.py`, not partial CSS snippets.

At the end, explain exactly which CSS sections you changed and confirm that no Python logic or functionality was modified.

If you cannot identify the correct Streamlit chat-message selectors, ask me for the browser HTML instead of guessing.

Here is my existing `app.py`:

[PASTE MY COMPLETE APP.PY HERE]

