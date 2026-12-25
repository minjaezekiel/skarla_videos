# Licensing

skarla is **dual-licensed**. Pick whichever fits what you are building.

| | open source | commercial |
|---|---|---|
| licence | [AGPL-3.0-or-later](LICENSE) | negotiated |
| cost | free | paid |
| you must publish your changes | yes, including over a network | no |
| embed in a closed-source app | no | yes |
| run a modified version as a hosted service | only if you publish the source | yes |

Both give you the same software. The only difference is what you owe in return.

## The open-source licence: AGPL-3.0-or-later

Use, modify and redistribute skarla freely, provided that anyone who receives
the software — **or merely interacts with it over a network** — can obtain the
complete corresponding source of your version under the same licence.

That network clause is section 13, and it is the whole reason this is the AGPL
and not the GPL. Hosting a modified skarla as a web service counts as
distribution here, even though you never ship a file to anyone.

Practically, the AGPL suits you if:

* you are evaluating, learning, or doing research;
* you are building something you are happy to release under the AGPL too;
* you run it internally and do not expose a modified version to outside users.

It does **not** suit you if you want to ship skarla inside a proprietary
desktop or mobile application, or run a modified version as a closed service.
For those, take the commercial licence.

## The commercial licence

A commercial licence removes the AGPL's reciprocity obligations. It is the
right choice if you want to:

* embed skarla in a closed-source application, including an **Android or iOS
  app** distributed through an app store;
* run a modified version as a hosted service without publishing your changes;
* redistribute it under your own terms as part of a larger product;
* obtain a warranty or indemnity, which the AGPL expressly disclaims.

Contact the copyright holder to arrange one.

## Why it is structured this way

skarla is the work of a single author, which is the only reason dual-licensing
is possible: **you cannot relicense code you do not own.** The AGPL protects the
project from being taken closed or hosted against it, and the commercial
exception means that anyone who needs those freedoms can simply buy them. This
is the model used by Qt, MongoDB (pre-SSPL), GitLab and Grafana.

## Contributing, and why sign-off matters

Because the commercial licence depends on sole ownership, contributions must be
made under terms that preserve it. Sign your commits off under the
[Developer Certificate of Origin](https://developercertificate.org/):

```bash
git commit -s
```

Substantial contributions may additionally be asked to sign a contributor
licence agreement assigning or licensing the copyright, so that the commercial
offering can continue to include that code. **One merged contribution without
this and the project can no longer be dual-licensed as a whole** — the
commercial licence would stop being yours to grant.

## Dependencies

skarla bundles nothing. NumPy (BSD-3-Clause), Pillow (MIT-CMU) and OpenCV
(Apache-2.0, optional) are all permissive and all compatible with the AGPL —
Apache-2.0 is one-way compatible with AGPLv3, which is the direction this needs.
ffmpeg, when present, is invoked as a separate process and is never linked.

See [THIRD-PARTY.md](THIRD-PARTY.md) for the full audit.

## Using your own likeness

Separately from the software licence, the avatar, puppet and voice tooling is
built for your own likeness with your consent, or a consenting subject's. A
licence to the software is not permission to animate someone who has not
agreed to it. See [PUPPET.md](PUPPET.md) and [VOICE.md](VOICE.md).
