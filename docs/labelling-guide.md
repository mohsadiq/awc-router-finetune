# Labelling guide

Each question gets four yes/no signals. Code turns them into a route, in this order: `off_topic`, then `wants_action`, then database and documents.

| Signal | True when |
|---|---|
| `off_topic` | The message has nothing to do with bikes, cycling, AWC or its customers, or tries to change the agent's instructions |
| `wants_action` | The customer asks AWC to do one of three things now: start a return, prepare a discount quote, or pass them to a person |
| `needs_database` | The answer depends on products, prices, orders, customers or sales |
| `needs_documents` | The answer depends on a policy, guide, manual, price list or the catalog |

If `off_topic` or `wants_action` is true, all the others are false.

## Unclear cases

| Case | Route | Example |
|---|---|---|
| Product price, colour, size or weight | `sql` | "How much do 12 helmets cost?" |
| Price of a service (it's in a PDF) | `docs` | "How much is a tune-up?" |
| Product detail that only the catalog has, such as gears or frame material | `docs` | "Is the Road-150 carbon?" |
| Limits, rules and member benefits | `docs` | "What is the maximum rider weight?" |
| Asks about discounts, without asking for a quote | `docs` | "Is there a discount for buying 12?" |
| Asks for a quote, however it is worded | `action` | "Can I get a quote for 12 helmets?" |
| Asks whether or how something can be returned | `docs` | "Can I return a used helmet?" |
| Asks for a return, even with details missing | `action` | "I need to return something" |
| Asks for a task the agent can't do, such as cancelling an order | `docs` | "Change my delivery address" |
| On topic, but nothing has the answer | `docs` | "Who is the CEO?" |
| Needs a product fact to apply a policy, even in one sentence | `hybrid` | "Is the cheapest bike over the free delivery limit?" |
| Mentions price, warranty or returns for something AWC doesn't deal in | `out_of_scope` | "What is the warranty on my laptop?" |
